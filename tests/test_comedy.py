"""Comedy mode tests. Everything is synthetic: no laugh model is downloaded and no real video is read."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from roughcut import laughs, select


def make_segs(n=20, step=4.0, length=3.0):
    """A set where each line takes `length` seconds and a new line starts every `step` seconds."""
    return [{"id": i, "start": i * step, "end": i * step + length, "text": f"line {i} with a few more words here"}
            for i in range(n)]


def ev(start, dur, size="medium", score=None, peak=0.8):
    return {"start": start, "end": round(start + dur, 2), "duration": dur, "peak": peak,
            "score": score if score is not None else round(dur * 0.6, 3), "size": size}


class EventTests(unittest.TestCase):
    def test_threshold_merge_and_drop(self):
        hop = 0.25
        times = np.arange(0, 20, hop) + 0.5
        scores = np.zeros_like(times)
        scores[(times >= 3) & (times < 5)] = 0.9      # a laugh...
        scores[(times >= 5.25) & (times < 6)] = 0.9   # ...with a breath in it: merged into one
        scores[(times >= 10) & (times < 10.25)] = 0.9  # one stray window: too short once smoothed
        scores[(times >= 14) & (times < 16)] = 0.15   # quiet murmur under the threshold
        events = laughs.find_events(times, scores, threshold=0.2, hop=hop, smooth_k=1, min_dur=0.4)
        self.assertEqual(len(events), 1)
        e = events[0]
        self.assertAlmostEqual(e["start"], 2.875, places=2)
        self.assertAlmostEqual(e["end"], 5.875, places=2)
        self.assertAlmostEqual(e["score"], round(e["duration"] * np.mean(scores[(times >= 3) & (times <= 5.75)]), 3), places=2)

    def test_gap_too_long_is_two_laughs(self):
        times = np.arange(0, 10, 0.25)
        scores = np.where((times >= 1) & (times < 2) | (times >= 3) & (times < 4), 0.9, 0.0)
        self.assertEqual(len(laughs.find_events(times, scores, smooth_k=1)), 2)

    def test_sizes_are_relative_to_the_set(self):
        quiet_room = laughs.size_events([{"score": s} for s in (0.1, 0.2, 0.3, 0.4)])
        hot_room = laughs.size_events([{"score": s * 10} for s in (0.1, 0.2, 0.3, 0.4)])
        self.assertEqual([e["size"] for e in quiet_room], [e["size"] for e in hot_room])
        self.assertEqual(quiet_room[-1]["size"], "big")
        self.assertEqual(quiet_room[0]["size"], "small")

    def test_labels_found_by_name_not_position(self):
        labels = ["Speech", "Cheering", "Dog", "Laughter", "Snicker", "Music", "Applause", "Chuckle, chortle"]
        idx = laughs.label_indices(labels)
        self.assertEqual(idx[3], 1.0)      # Laughter
        self.assertEqual(idx[1], 0.6)      # Cheering counts less
        self.assertNotIn(0, idx)           # Speech is not a laugh
        with self.assertRaises(ValueError):
            laughs.label_indices(["Speech", "Music"])

    def test_loudness_fallback_hears_laughs_in_gaps(self):
        rate = 16000
        rng = np.random.default_rng(1)
        audio = (rng.standard_normal(rate * 20) * 0.003).astype(np.float32)      # room tone
        audio[: rate * 6] = rng.standard_normal(rate * 6) * 0.1                   # the comic talking, 0-6 s
        audio[int(rate * 6.5) : rate * 9] = rng.standard_normal(int(rate * 2.5)) * 0.2  # the room laughing
        segs = [{"start": 0.0, "end": 6.0, "text": "setup and punchline"}]
        times, scores = laughs.loudness_scores(audio, rate, segs)
        self.assertTrue((scores[times < 6] == 0).all())                         # speech is never a laugh
        events = laughs.find_events(times, scores, threshold=0.2)
        self.assertEqual(len(events), 1)
        # 1 s windows blur the edges by up to half a window each side
        self.assertTrue(5.5 <= events[0]["start"] <= 7.0 and 8.5 <= events[0]["end"] <= 10)


class FakePannsTests(unittest.TestCase):
    def test_panns_path_scores_laugh_windows(self):
        labels = ["Speech", "Laughter", "Applause"]

        class Tagger:
            def __init__(self, checkpoint_path=None, device="cpu"):
                pass

            def inference(self, batch):
                # Loud windows are "laughter"; applause at 0.5 counts as 0.5 x 0.6 = 0.3.
                loud = np.abs(batch).mean(axis=1) > 0.1
                out = np.zeros((len(batch), 3), dtype=np.float32)
                out[:, 0] = 0.9
                out[loud, 1] = 0.8
                out[:, 2] = 0.5
                return out, None

        fake = types.SimpleNamespace(AudioTagging=Tagger, labels=labels)
        rate = laughs.PANNS_RATE
        audio = np.zeros(rate * 6, dtype=np.float32)
        audio[rate * 2 : rate * 4] = 0.5
        fake_torch = types.SimpleNamespace(load=lambda *a, **k: None)
        with mock.patch.dict(sys.modules, {"panns_inference": fake, "torch": fake_torch}), \
                mock.patch.object(laughs, "ensure_panns_files", return_value=Path("ckpt.pth")):
            times, scores = laughs.panns_scores(audio, batch=4)
        self.assertEqual(len(times), len(scores))
        self.assertAlmostEqual(float(scores[times < 1.4].max()), 0.3, places=5)   # applause only, weighted down
        self.assertAlmostEqual(float(scores[(times > 2.6) & (times < 3.4)].min()), 0.8, places=5)  # laughter


class CheckpointLoadTests(unittest.TestCase):
    def test_old_checkpoints_load_only_while_building_the_model(self):
        calls = []
        fake_torch = types.SimpleNamespace(load=lambda *a, **k: calls.append(k) or "model")
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            original = fake_torch.load
            with laughs._old_checkpoints_allowed():
                fake_torch.load("ckpt.pth", map_location="cpu")
            self.assertIs(fake_torch.load, original)          # restored afterwards
        self.assertEqual(calls[0]["weights_only"], False)
        self.assertEqual(calls[0]["map_location"], "cpu")


class TranscriptTests(unittest.TestCase):
    def test_laugh_attaches_to_the_line_it_follows(self):
        segs = make_segs(5)  # lines at 0-3, 4-7, 8-11, ...
        by_seg = laughs.attach(segs, [ev(2.0, 1.0), ev(7.8, 1.0), ev(11.2, 1.0)])
        self.assertEqual(sorted(by_seg), [0, 1, 2])   # during line 0; 0.8 s after line 1; 0.2 s after line 2
        # More than 1.5 s after a line and before the next one starts: nobody gets it.
        sparse = [{"id": 0, "start": 0.0, "end": 3.0, "text": "a"}, {"id": 1, "start": 10.0, "end": 12.0, "text": "b"}]
        self.assertEqual(laughs.attach(sparse, [ev(5.0, 1.0)]), {})

    def test_confident_speech_over_a_laugh_is_kept(self):
        # A comic talking over the laugh: short, inside the laugh, but Whisper was sure of it.
        segs = [{"id": 0, "start": 5.6, "end": 6.9, "text": "I'm not gonna lie to you guys.", "logprob": -0.2, "no_speech": 0.01}]
        self.assertEqual(len(laughs.drop_laugh_words(segs, [ev(5.2, 2.5)])), 1)

    def test_old_transcripts_without_confidence_drop_nothing(self):
        segs = [{"id": 0, "start": 5.6, "end": 6.4, "text": "Ha ha."}]
        self.assertEqual(len(laughs.drop_laugh_words(segs, [ev(5.2, 2.5)])), 1)

    def test_words_heard_inside_a_laugh_are_dropped(self):
        segs = [{"id": 0, "start": 0.0, "end": 5.0, "text": "here is the setup for the joke"},
                {"id": 1, "start": 5.6, "end": 6.4, "text": "Ha ha.", "logprob": -1.4, "no_speech": 0.3},
                {"id": 2, "start": 8.0, "end": 12.0, "text": "and the follow up tag lands here"}]
        kept = laughs.drop_laugh_words(segs, [ev(5.2, 2.5)])
        self.assertEqual([s["text"] for s in kept], ["here is the setup for the joke", "and the follow up tag lands here"])
        self.assertEqual([s["id"] for s in kept], [0, 1])

    def test_long_line_over_a_laugh_is_kept(self):
        segs = [{"id": 0, "start": 0.0, "end": 6.0, "text": "she keeps talking right through the laugh and finishes"}]
        self.assertEqual(len(laughs.drop_laugh_words(segs, [ev(0.5, 5.0)])), 1)

    def test_annotated_transcript_marks_laughs(self):
        segs = make_segs(3)
        text = laughs.annotate(segs, [ev(7.5, 3.1, "big")])
        lines = text.splitlines()
        self.assertTrue(lines[1].startswith("[1] 4.0-7.0:"))
        self.assertEqual(lines[2], "[LAUGH 3.1s big]")
        self.assertEqual(len(lines), 4)


class EndExtensionTests(unittest.TestCase):
    def clip(self, a, b, segs):
        return select._clip(segs, a, b)

    def test_end_runs_through_last_laugh(self):
        segs = make_segs(6)
        c = laughs.extend_ends([self.clip(0, 2, segs)], segs, [ev(3.2, 0.8), ev(11.1, 1.2)])[0]
        self.assertEqual(c["speech_end"], 11.0)
        self.assertAlmostEqual(c["end"], 11.1 + 1.2 + 0.5)
        self.assertAlmostEqual(c["duration"], c["end"] - c["start"], places=2)
        self.assertEqual(len(c["laughs"]), 2)

    def test_end_is_capped(self):
        segs = make_segs(6)
        c = laughs.extend_ends([self.clip(0, 2, segs)], segs, [ev(11.2, 6.0, "big")])[0]
        self.assertAlmostEqual(c["end"], 11.0 + 2.5)

    def test_no_laugh_keeps_speech_end(self):
        segs = make_segs(6)
        c = laughs.extend_ends([self.clip(0, 2, segs)], segs, [])[0]
        self.assertEqual(c["end"], 11.0)
        self.assertEqual(c["laughs"], [])


class ComedyHeuristicTests(unittest.TestCase):
    def setUp(self):
        self.segs = make_segs(30)  # 0-119 s

    def test_ranks_by_laughs_and_ends_on_the_big_one(self):
        events = laughs.size_events([
            dict(ev(31.2, 1.0), score=0.5),   # after line 7
            dict(ev(39.2, 3.0), score=2.5),   # after line 9: the big laugh
            dict(ev(83.2, 1.0), score=0.4),   # after line 20
        ])
        picks = select.pick_comedy_heuristic(self.segs, 1, 15, 30, events)
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0]["end_segment"], 9)   # ends on the line that got the big laugh
        self.assertLessEqual(picks[0]["start_segment"], 7)

    def test_starting_mid_laugh_is_penalized(self):
        events = laughs.size_events([dict(ev(30.5, 2.0), score=1.0), dict(ev(55.2, 1.0), score=1.0)])
        by_seg = laughs.attach(self.segs, events)
        clean = select._comedy_score(self.segs, 9, 13, by_seg, events)
        # Line 8 starts at 32.0, while the laugh at 30.5-32.5 is still going.
        mid = select._comedy_score(self.segs, 8, 13, by_seg, events)
        self.assertLess(mid, clean)

    def test_short_llm_answer_is_topped_up_from_laughs(self):
        events = laughs.size_events([dict(ev(39.2, 1.5), score=2.0), dict(ev(83.2, 1.5), score=1.5),
                                     dict(ev(111.2, 1.5), score=1.0)])
        one = [{"start_segment": 5, "end_segment": 9, "title": "t", "hook": "h", "thumbnail_text": "x", "why": "w"},
               {"start_segment": 0, "end_segment": 29, "title": "too long"}]
        with mock.patch.object(select, "pick_with_llm", return_value=one):
            picks = select.pick_moments(self.segs, 3, 15, 30, laughs=events)
        self.assertEqual(len(picks), 3)
        self.assertEqual(sorted(p["picked_by"] for p in picks), ["comedy heuristic", "comedy heuristic", "llm"])
        spans = sorted((p["start_segment"], p["end_segment"]) for p in picks)
        self.assertTrue(all(b1 < a2 for (_, b1), (a2, _) in zip(spans, spans[1:])))

    def test_no_laughs_falls_back_to_standard_heuristic(self):
        with mock.patch.object(select, "pick_with_llm", side_effect=RuntimeError("offline")):
            picks = select.pick_moments(self.segs, 2, 15, 30, laughs=[])
        self.assertEqual(len(picks), 2)
        self.assertTrue(all(p["picked_by"] == "heuristic" for p in picks))

    def test_llm_sees_laughs_and_comedy_prompt(self):
        captured = {}
        picks = [{"start_segment": 5, "end_segment": 9, "title": "t", "hook": "h", "thumbnail_text": "x", "why": "w"}]

        class Msgs:
            def create(self, **k):
                captured.update(k)
                return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps({"clips": picks}))])

        fake = types.SimpleNamespace(Anthropic=lambda: types.SimpleNamespace(messages=Msgs()))
        events = laughs.size_events([dict(ev(39.2, 1.5), score=2.0)])
        with mock.patch.dict(sys.modules, {"anthropic": fake}):
            out = select.pick_moments(self.segs, 1, 15, 30, laughs=events)
        prompt = captured["messages"][0]["content"]
        self.assertIn("stand-up comedy set", prompt)
        self.assertIn(f"[9] 36.0-39.0: line 9 with a few more words here\n[LAUGH 1.5s {events[0]['size']}]", prompt)
        self.assertEqual(out[0]["picked_by"], "llm")
        self.assertAlmostEqual(out[0]["end"], 39.2 + 1.5 + 0.5)   # extended through the laugh after validation


class DetectCacheTests(unittest.TestCase):
    def test_new_threshold_reuses_cached_scores(self):
        with tempfile.TemporaryDirectory() as d:
            times = list(np.arange(0, 10, 0.25) + 0.5)
            scores = [0.5 if 3 <= t < 5 else 0.1 for t in times]
            Path(d, "laughs.json").write_text(json.dumps({"method": "loudness", "hop": 0.25, "times": times, "scores": scores}))
            with mock.patch("roughcut.transcribe.load_audio", side_effect=AssertionError("should not decode audio")):
                low = laughs.detect("x.mov", [], Path(d), threshold=0.05, use_panns=False)
                high = laughs.detect("x.mov", [], Path(d), threshold=0.3, use_panns=False)
            self.assertGreater(low["events"][0]["duration"], high["events"][0]["duration"])
            self.assertEqual(json.loads(Path(d, "laughs.json").read_text())["threshold"], 0.3)


class ResolveMarkerTests(unittest.TestCase):
    def test_markers_inside_clip_colored_by_size(self):
        from roughcut.resolve_export import laugh_markers
        clip = {"start": 10.0, "end": 20.0, "laughs": [ev(12.0, 2.0, "big"), ev(19.0, 3.0, "small"), ev(25.0, 1.0)]}
        mk = laugh_markers(clip, 24.0)
        self.assertEqual([m["frame"] for m in mk], [48, 216])
        self.assertEqual([m["color"] for m in mk], ["Red", "Green"])
        self.assertEqual(mk[1]["duration"], 240 - 216)   # trimmed to the clip's end


def write_set(folder: Path, name: str, segs, events):
    """A fake set: an empty video file plus the transcript and laugh scores roughcut would have cached."""
    video = folder / f"{name}.mp4"
    video.write_bytes(b"")
    return video


def fake_scores(events, duration):
    times = np.arange(0, duration, 0.25) + 0.5
    scores = np.zeros_like(times)
    for e in events:
        scores[(times >= e["start"]) & (times <= e["end"])] = 0.9
    return {"method": "loudness", "hop": 0.25, "times": [float(t) for t in times], "scores": [float(s) for s in scores]}


class EndToEndTests(unittest.TestCase):
    """roughcut set.mp4 --comedy with a fake transcript and fake laughs: picks, README, captions, EDL and Resolve."""

    def setUp(self):
        self.segs = make_segs(30)
        self.events = [ev(31.2, 1.5), ev(39.2, 3.0), ev(51.3, 2.0), ev(83.1, 1.0)]

    def run_cli(self, d, extra=()):
        from roughcut import cli
        tr = Path(d, "transcript.json")
        tr.write_text(json.dumps({"segments": self.segs}))
        lj = Path(d, "laughs_in.json")
        lj.write_text(json.dumps(fake_scores(self.events, 120)))
        video = Path(d, "set.mp4")
        video.write_bytes(b"")
        with mock.patch.object(cli, "probe") as probe, mock.patch.object(cli, "render_vertical"), \
                mock.patch.object(cli, "grab_thumbnails"):
            probe.return_value = mock.Mock(path=str(video), duration=120.0, fps=24.0, width=1920, height=1080,
                                           start_tc="00:00:00:00")
            cli.main([str(video), "--comedy", "--transcript", str(tr), "--laughs", str(lj), "-o", d + "/out",
                      "--no-llm", "--max", "30", *extra])
        return Path(d, "out")

    def test_comedy_run(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.run_cli(d)
            clips = json.loads((out / "clips.json").read_text())["clips"]
            readme = (out / "README.md").read_text()
            srt = (out / "clips" / "clip_01.srt").read_text()
            edl = (out / "roughcut.edl").read_text()
            script = (out / "resolve_vertical_timeline.py").read_text()

        self.assertTrue(1 <= len(clips) <= 3)
        best = max(clips, key=lambda c: sum(e["score"] for e in c["laughs"]))
        self.assertGreater(best["end"], best["speech_end"])        # runs on through the laugh
        self.assertLessEqual(best["end"], best["speech_end"] + 2.5)
        self.assertIn("## Laughs", readme)
        self.assertIn("Laughs per minute", readme)
        self.assertIn("- **Laughs:**", readme)
        # Captions stop at the speech, not at the end of the laugh.
        last_cue_end = srt.strip().splitlines()[-2].split(" --> ")[1]
        h, m, rest = last_cue_end.split(":")
        cue_end = int(h) * 3600 + int(m) * 60 + float(rest.replace(",", "."))
        c1 = clips[0]
        self.assertAlmostEqual(cue_end, c1["speech_end"] - c1["start"], places=2)
        # The EDL cuts at the extended end.
        from roughcut.media import frames_to_tc
        self.assertIn(frames_to_tc(round(c1["end"] * 24), 24.0), edl)
        self.assertIn('"markers"', script)
        self.assertIn("AddMarker", script)

    def test_batch_keeps_going_after_a_bad_file(self):
        from roughcut import cli
        with tempfile.TemporaryDirectory() as d:
            sets = Path(d, "sets")
            sets.mkdir()
            for name in ("bad", "good"):
                (sets / f"{name}.mp4").write_bytes(b"")
                out = Path(d, "out", name)
                out.mkdir(parents=True)
                (out / "transcript.json").write_text(json.dumps({"segments": self.segs}))
                (out / "laughs.json").write_text(json.dumps(fake_scores(self.events, 120)))

            def fake_probe(path):
                if "bad" in path:
                    raise SystemExit(f"No video stream found in {path}")
                return mock.Mock(path=path, duration=120.0, fps=24.0, width=1920, height=1080, start_tc="00:00:00:00")

            with mock.patch.object(cli, "probe", side_effect=fake_probe), mock.patch.object(cli, "render_vertical"), \
                    mock.patch.object(cli, "grab_thumbnails"):
                code = cli.main([str(sets), "--comedy", "--no-panns", "--no-llm", "-o", d + "/out", "--max", "30"])
            self.assertEqual(code, 1)
            self.assertTrue(Path(d, "out", "good", "clips.json").exists())
            self.assertFalse(Path(d, "out", "bad", "clips.json").exists())

    def test_comedy_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.run_cli(d)
            self.assertLessEqual(len(json.loads((out / "clips.json").read_text())["clips"]), 3)
        with tempfile.TemporaryDirectory() as d:
            out = self.run_cli(d, extra=("-n", "1"))
            self.assertEqual(len(json.loads((out / "clips.json").read_text())["clips"]), 1)


if __name__ == "__main__":
    unittest.main()
