"""Clean mode rules, on small made-up transcripts. Real-footage scoring lives outside the repo (answer key)."""
import unittest

import numpy as np

from roughcut.clean import edl
from roughcut.clean.audio import HOP
from roughcut.clean.rules import decide
from roughcut.clean.resolve import plan as resolve_plan, standard_fps
from roughcut.clean.score import resolve
from roughcut.clean.words import flatten


def say(text: str, start: float = 0.0, step: float = 0.3, gaps: dict | None = None) -> list[dict]:
    """Word-timed transcript from text: one word every `step` seconds, plus extra silence after word index k."""
    words, t = [], start
    for k, w in enumerate(text.split()):
        words.append({"w": w, "start": round(t, 3), "end": round(t + step * 0.8, 3), "p": 0.9})
        t += step + (gaps or {}).get(k, 0.0)
    return flatten([{"words": words}])


class Lab(dict):
    """Decisions by word text: lab["like,"] is the first "like,", lab["like", 2] the third "like"."""
    def __init__(self, words, L):
        super().__init__()
        self.words, self.L = words, L
        for k, w in enumerate(words):
            super().__setitem__(f"{w['w']}@{k}", (L.action[k], L.kind[k]))

    def __getitem__(self, key):
        if isinstance(key, str) and "@" in key:
            return dict.__getitem__(self, key)
        text, nth = (key, 0) if isinstance(key, str) else key
        ks = [k for k, w in enumerate(self.words) if w["w"] == text]
        k = ks[nth]
        return self.L.action[k], self.L.kind[k]


def labels_for(text, **kw):
    words = say(text, **kw)
    L, _ = decide(words)
    return words, Lab(words, L)


def loudness(words, duration, extra=()):
    """A fake RMS track: loud while words are spoken (and during `extra` sounds), quiet otherwise."""
    rms = np.full(int(duration / HOP), 0.001, np.float32)
    for a, b in [(w["start"], w["end"]) for w in words] + list(extra):
        rms[int(a / HOP):int(b / HOP)] = 0.1
    return rms


class FillerTests(unittest.TestCase):
    def test_hard_fillers_are_cut(self):
        _, lab = labels_for("Um, my name is James. It is, uh, good.")
        self.assertEqual(lab["Um,"], ("cut", "filler"))
        self.assertEqual(lab["uh,"], ("cut", "filler"))
        self.assertEqual(lab["James."][0], "keep")

    def test_like_as_a_verb_is_kept_and_as_a_filler_is_marked(self):
        _, lab = labels_for("I like telling stories. It's like, scrubbing through pauses. Tools like this help.")
        self.assertEqual(lab["like"][0], "keep")
        self.assertEqual(lab["like,"], ("marker", "like"))
        self.assertEqual(lab["like", 1][0], "keep")

    def test_you_know_and_kind_of_depend_on_context(self):
        _, lab = labels_for("It's the cleanup, you know? If you edit, you know the feeling. "
                            "It's kind of leaves a marker so I can pick what kind of cut.")
        self.assertEqual(lab["you"], ("marker", "you know"))
        self.assertEqual(lab["you", 2][0], "keep")
        self.assertEqual(lab["kind"], ("marker", "kind of"))
        self.assertEqual(lab["kind", 1][0], "keep")

    def test_zero_length_filler_gets_a_length(self):
        words = flatten([{"words": [{"w": "Um,", "start": 1.0, "end": 1.0}, {"w": "hi", "start": 3.0, "end": 3.3}]}])
        self.assertAlmostEqual(words[0]["end"], 1.6)


class RetakeTests(unittest.TestCase):
    def test_restarted_phrase_is_cut(self):
        _, lab = labels_for("Every hour of footage takes, every hour of footage takes me four hours.")
        self.assertTrue(all(lab[k][0] == "cut" for k in ["Every@0", "hour@1", "of@2", "footage@3", "takes,@4"]))
        self.assertEqual(lab["every"][0], "keep")

    def test_a_list_is_not_a_restart(self):
        _, lab = labels_for("I shoot, I edit, and I build tools. I like telling stories and I like people.")
        self.assertTrue(all(v[0] != "cut" for v in lab.values()), lab)

    def test_one_word_restart_needs_matching_words_after_it(self):
        _, lab = labels_for("If you, if you've ever edited a video. So I, so, um, I started.")
        self.assertEqual(lab["If"][0], "cut")
        self.assertEqual(lab["So"][0], "cut")
        self.assertEqual(lab["so,"], ("marker", "so"))

    def test_the_last_take_wins_and_the_cue_is_cut(self):
        words, lab = labels_for("That's how it started in March. Let me do that again. "
                                "That's how it started in March. That's how it started in November.")
        march = [k for k, w in enumerate(words) if w["w"] == "March."]
        self.assertTrue(all(lab[f"March.@{k}"] == ("cut", "retake") for k in march))
        self.assertEqual(len(march), 2)
        self.assertEqual(lab["Let"], ("cut", "cue"))
        self.assertEqual(lab["November."][0], "keep")

    def test_cue_split_by_a_long_pause_is_still_a_cue(self):
        _, lab = labels_for("It is creative. Let me finish this. It is not creative at all.", gaps={4: 3.0})
        self.assertEqual(lab["finish"][0], "cut")

    def test_reworded_retake_is_only_marked(self):
        _, lab = labels_for("The tool picks the best cuts for me. The tool finds the strongest moments in order.")
        self.assertEqual(lab["The"], ("marker", "retake?"))
        self.assertEqual(lab["picks"][0], "keep")

    def test_different_lines_are_not_retakes(self):
        _, lab = labels_for("It trims dead air. It removes filler words. And it catches retakes.")
        self.assertTrue(all(v[0] == "keep" for v in lab.values()), lab)


class EditTests(unittest.TestCase):
    def test_long_pause_is_shortened_to_the_pace(self):
        words = say("Hello there. Next line.", start=1.0, gaps={1: 3.0})
        L, _ = decide(words)
        res = edl.build(words, L, loudness(words, 10.0), 10.0, "teaching")
        pauses = [c for c in res["cuts"] if c["action"] == "shorten"]
        self.assertEqual(len(pauses), 1)
        gap = words[2]["start"] - words[1]["end"]
        self.assertAlmostEqual(gap - (pauses[0]["end"] - pauses[0]["start"]), 0.4, delta=0.1)

    def test_cut_filler_never_clips_the_words_around_it(self):
        words = say("My name, um, is James.", start=1.0)
        L, _ = decide(words)
        res = edl.build(words, L, loudness(words, 5.0), 5.0, "teaching")
        for c in res["cuts"]:
            for w in words:
                if L.kept(w["i"]):
                    self.assertFalse(c["start"] < w["end"] - 0.01 and c["end"] > w["start"] + 0.01, (c, w))
        um = words[2]
        self.assertTrue(any(c["start"] <= um["start"] + 0.05 and c["end"] >= um["end"] - 0.05 for c in res["cuts"]))

    def test_voice_with_no_word_between_lines_is_cut(self):
        words = say("First line here. Second line here.", start=1.0, gaps={2: 2.0})
        L, _ = decide(words)
        sound = (words[2]["end"] + 0.7, words[2]["end"] + 1.3)
        res = edl.build(words, L, loudness(words, 8.0, [sound]), 8.0, "teaching")
        self.assertTrue(any(c["start"] <= sound[0] and c["end"] >= sound[1] for c in res["cuts"]), res["cuts"])

    def test_head_and_tail_are_trimmed(self):
        words = say("Only line.", start=3.0)
        L, _ = decide(words)
        res = edl.build(words, L, loudness(words, 9.0), 9.0, "teaching")
        self.assertEqual(res["keep"][0][0] > 2.5, True)
        self.assertLess(res["keep"][-1][1], 5.0)


class ScoreTests(unittest.TestCase):
    def test_moment_resolves_from_word_start_and_count(self):
        words = say("one two three four")
        self.assertEqual(resolve({"at": 0.3, "n": 2}, words), (0.3, words[2]["end"]))
        self.assertIsNone(resolve({"at": 5.0, "n": 1}, words))
        self.assertEqual(resolve({"span": [1, 2]}, words), (1, 2))


if __name__ == "__main__":
    unittest.main()


class OpeningTests(unittest.TestCase):
    def test_setup_talk_is_cut_but_a_real_short_opener_is_only_marked(self):
        _, lab = labels_for("Okay, you ready? Alright. My name is James and I run a studio.")
        self.assertEqual(lab["Okay,"], ("cut", "pre-roll"))
        self.assertEqual(lab["Alright."], ("cut", "pre-roll"))
        _, lab = labels_for("Hi everyone. My name is James and I run a studio.")
        self.assertEqual(lab["Hi"], ("marker", "opening"))
        self.assertEqual(lab["everyone."][0], "keep")


class ResolvePlanTests(unittest.TestCase):
    def test_pieces_follow_each_other_and_markers_land_on_the_cut_timeline(self):
        clean = {"keep": [[1.0, 3.0], [5.0, 6.0]],
                 "markers": [{"time": 2.0, "kind": "like", "text": "", "reason": ""},
                             {"time": 4.0, "kind": "pause", "text": "", "reason": ""},
                             {"time": 5.5, "kind": "retake?", "text": "", "reason": ""}]}
        p = resolve_plan(clean, 24.0, "/x.mov", "x clean")
        self.assertEqual([(q["src_in"], q["frames"], q["rec"]) for q in p["pieces"]], [(24, 48, 0), (120, 24, 48)])
        self.assertEqual([(m["piece"], m["offset"], m["color"]) for m in p["markers"]],
                         [(0, 24, "Yellow"), (1, 0, "Purple"), (1, 12, "Red")])

    def test_phone_frame_rates_snap_to_standard(self):
        self.assertEqual(standard_fps(23.9975), 24.0)
        self.assertEqual(standard_fps(29.97), 29.97)
        self.assertEqual(standard_fps(23.976), 23.976)
