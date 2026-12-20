"""Reference tests: edits with known cuts are made by ffmpeg on the spot; Claude's brief is mocked."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from roughcut import reference

COLORS = ["black", "white"]   # alternate dark and bright, so every cut is a clear change


def make_edit(path, lengths):
    """A test 'edit': solid-color shots of the given lengths, back to back."""
    inputs, filt = [], []
    for i, d in enumerate(lengths):
        inputs += ["-f", "lavfi", "-i", f"color=c={COLORS[i % len(COLORS)]}:s=160x284:r=24:d={d}"]
        filt.append(f"[{i}:v]")
    graph = "".join(filt) + f"concat=n={len(lengths)}:v=1:a=0[v]"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[v]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


class MeasureTests(unittest.TestCase):
    def test_bursts(self):
        self.assertEqual(reference.bursts([1.0, 0.1, 0.1, 0.1, 0.1, 1.0, 0.1, 0.1]), 1)
        self.assertEqual(reference.bursts([0.1] * 5), 1)
        self.assertEqual(reference.bursts([1.0, 1.0]), 0)

    def test_measure_an_edit(self):
        with tempfile.TemporaryDirectory() as d:
            lengths = [1.0, 0.125, 0.125, 0.125, 0.125, 0.125, 1.5, 0.75, 1.0, 0.75]
            m = reference.measure(make_edit(Path(d) / "ref.mp4", lengths))
            self.assertEqual(m["shots"], len(lengths))
            self.assertEqual(m["bursts"], 1)                               # the fast flash is spotted
            self.assertAlmostEqual(m["median"], 1.0, delta=0.15)           # typical shot, flash left out
            self.assertIsNone(m["on_hits"])                                # no audio to judge against

    def test_combine(self):
        style = reference.combine([{"median": 0.6, "p10": 0.4, "p90": 1.0, "bursts": 0, "on_hits": False},
                                   {"median": 0.8, "p10": 0.5, "p90": 1.4, "bursts": 2, "on_hits": False}])
        self.assertAlmostEqual(style["target"], 0.7)
        self.assertTrue(style["flash"])
        self.assertFalse(style["on_hits"])
        self.assertLessEqual(style["min_shot"], style["target"])
        self.assertGreaterEqual(style["max_shot"], style["target"] * 1.5)
        self.assertEqual(reference.combine([])["target"], reference.DEFAULT_STYLE["target"])


def with_clicks(video, out, seconds):
    """Put a click track (a click every half second) under a test edit."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_recap import click_track

    song = click_track(Path(out).with_suffix(".wav"), bpm=120, seconds=seconds + 1, quiet_until=0)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video, "-i", song, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-shortest", str(out)], check=True)
    return str(out)


class HitTests(unittest.TestCase):
    def test_cuts_on_and_off_the_music(self):
        with tempfile.TemporaryDirectory() as d:
            # the click track starts at 0.5s and clicks every 0.5s: cuts on clicks vs cuts that ignore them
            on = [1.0, 0.5, 1.0, 1.5, 0.5, 1.0, 0.5, 1.0, 1.5, 1.0]
            off = [0.83, 0.61, 1.37, 0.71, 1.13, 0.57, 1.29, 0.93, 0.66, 1.4]
            on_edit = with_clicks(make_edit(Path(d) / "on.mp4", on), Path(d) / "on_a.mp4", sum(on))
            off_edit = with_clicks(make_edit(Path(d) / "off.mp4", off), Path(d) / "off_a.mp4", sum(off))
            self.assertTrue(reference.measure(on_edit)["on_hits"])
            self.assertFalse(reference.measure(off_edit)["on_hits"])


class BriefTests(unittest.TestCase):
    def test_apply_brief(self):
        style = reference.apply_brief(dict(reference.DEFAULT_STYLE), {
            "crowd_share": 0.6, "open_with_room": False, "roll_call": False, "end_on": "stage",
            "favor": ["hands raised in worship"], "avoid": ["empty seats"], "notes": "warm"})
        self.assertEqual(style["crowd_every"], 1)                          # capped at a half
        self.assertFalse(style["open_room"])
        self.assertFalse(style["flash"])
        self.assertEqual(style["end_on"], "stage")
        none = reference.apply_brief(dict(reference.DEFAULT_STYLE), {"crowd_share": 0.0, "end_on": "nonsense"})
        self.assertEqual(none["crowd_every"], 0)                           # no crowd if that's what's asked
        self.assertEqual(none["end_on"], "crowd")
        wild = reference.apply_brief(dict(reference.DEFAULT_STYLE), {"crowd_share": "lots"})
        self.assertEqual(wild["crowd_every"], 3)

    def test_techniques_are_off_unless_asked(self):
        d = reference.DEFAULT_STYLE
        self.assertEqual((d["flash"], d["handoffs"], d["angle_runs"]), (False, 0, False))
        style = reference.apply_brief(dict(d), {"handoffs": 7, "angle_runs": True, "roll_call": True, "cut_on": "beat",
                                                "notes": "punchy}"})
        self.assertEqual((style["handoffs"], style["angle_runs"], style["flash"], style["on_hits"]), (3, True, True, False))
        self.assertEqual(style["notes"], "punchy")

    def test_reference_notes_reach_the_brief(self):
        with tempfile.TemporaryDirectory() as d:
            ref = make_edit(Path(d) / "ref.mp4", [0.5, 0.6, 0.5, 0.7])
            brief = {"crowd_share": 0.25, "open_with_room": True, "roll_call": True, "handoffs": 2, "angle_runs": True,
                     "cut_on": "beat_and_snare", "end_on": "crowd", "favor": [], "avoid": [], "notes": ""}
            with mock.patch.object(reference, "brief_with_llm", return_value=brief) as call:
                style = reference.build_style([[ref, "use its roll call,", "ignore its pace"]], "", True, Path(d))
            self.assertEqual(call.call_args[0][1][0]["note"], "use its roll call, ignore its pace")
            self.assertEqual((style["handoffs"], style["angle_runs"]), (2, True))

    def test_build_style(self):
        with tempfile.TemporaryDirectory() as d:
            ref = make_edit(Path(d) / "ref.mp4", [0.5, 0.6, 0.5, 0.7, 0.5, 0.6])
            brief = {"crowd_share": 0.25, "open_with_room": True, "roll_call": False, "end_on": "crowd",
                     "favor": ["the band mid-song"], "avoid": [], "notes": "fast and bright"}
            with mock.patch.object(reference, "brief_with_llm", return_value=brief) as call:
                style = reference.build_style([ref], "concert recap", True, Path(d))
            self.assertAlmostEqual(style["target"], 0.55, delta=0.1)       # the reference's quick pace
            self.assertEqual(style["prompt"], "concert recap")
            self.assertEqual(style["favor"], ["the band mid-song"])
            self.assertIn("Claude's brief", style["from"])
            self.assertEqual(call.call_args[0][2], "concert recap")
            self.assertTrue((Path(d) / "reference_01.jpg").exists())
            saved = json.loads((Path(d) / "style.json").read_text())
            self.assertEqual(saved["references"][0]["shots"], 6)
            with mock.patch.object(reference, "brief_with_llm", side_effect=RuntimeError("offline")):
                fallback = reference.build_style([ref], "", True, Path(d))
            self.assertEqual(fallback["from"], "references")

    def test_no_references_no_prompt_is_the_default(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(reference, "brief_with_llm") as call:
                style = reference.build_style([], "", True, Path(d))
            call.assert_not_called()
            self.assertEqual(style["target"], reference.DEFAULT_STYLE["target"])



class StoryOrderBriefTests(unittest.TestCase):
    def test_brief_can_turn_on_story_order(self):
        from roughcut import reference
        base = dict(reference.DEFAULT_STYLE, **{"from": "defaults"})
        self.assertFalse(base["story_order"])
        brief = {"crowd_share": 0.25, "open_with_room": True, "roll_call": False, "handoffs": 0, "angle_runs": False,
                 "cut_on": "beat", "end_on": "room", "story_order": True, "favor": [], "avoid": [], "notes": ""}
        self.assertTrue(reference.apply_brief(base, brief)["story_order"])
        self.assertIn("story_order", reference.BRIEF_SCHEMA["required"])

if __name__ == "__main__":
    unittest.main()
