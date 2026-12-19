"""Stills finder tests. Pictures are synthetic and videos are made by ffmpeg on the spot; Claude is mocked."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from roughcut import stills


def texture(h=480, w=270, seed=0):
    """A detailed, sharp picture (fine random texture) in mid-tones."""
    rng = np.random.default_rng(seed)
    return rng.integers(40, 200, (h, w, 3), dtype=np.uint8)


def make_video(path, seconds=4, size="270x480", keyint=6, pattern="testsrc2"):
    """A small test video: a moving test pattern with a keyframe every `keyint` frames at 12 fps."""
    src = f"{pattern}=size={size}:rate=12:duration={seconds}"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-c:v", "libx264",
                    "-g", str(keyint), "-keyint_min", str(keyint), "-sc_threshold", "0", "-pix_fmt", "yuv420p",
                    str(path)], check=True)
    return str(path)


class ScoreTests(unittest.TestCase):
    def test_sharp_beats_blurred(self):
        sharp = texture()
        soft = cv2.GaussianBlur(sharp, (0, 0), 4)
        self.assertGreater(stills.score_frame(sharp)["score"], stills.score_frame(soft)["score"])

    def test_dark_and_blown_out_lose_points(self):
        base = texture()
        dark = (base * 0.1).astype(np.uint8)
        blown = base.copy()
        blown[:200] = 255
        self.assertGreater(stills.score_frame(base)["score"], stills.score_frame(dark)["score"])
        self.assertGreater(stills.score_frame(base)["score"], stills.score_frame(blown)["score"])
        self.assertGreater(stills.score_frame(blown)["clipped"], 0.3)

    def test_score_is_plain_json(self):
        info = stills.score_frame(texture())
        json.dumps(info)  # numpy numbers would fail here
        self.assertFalse(info["face"])


class LogTests(unittest.TestCase):
    def test_flat_footage_is_log(self):
        flat = [np.clip(texture(seed=i) * 0.6 + 30, 0, 255).astype(np.uint8) for i in range(3)]  # ~54..150
        self.assertTrue(stills.is_log(flat))

    def test_full_range_is_not_log(self):
        full = []
        for i in range(3):
            f = texture(seed=i)
            f[:20] = 0
            f[-20:] = 255
            full.append(f)
        self.assertFalse(stills.is_log(full))
        self.assertFalse(stills.is_log([None]))


class ChoiceTests(unittest.TestCase):
    def test_moments_are_spread_out(self):
        rows = [{"t": t, "score": s} for t, s in [(1, 9), (2, 8.9), (3, 8.8), (8, 5), (12, 7)]]
        self.assertEqual([r["t"] for r in stills.moments(rows, 3, gap=4)], [1, 12, 8])

    def test_near_duplicates(self):
        ramp = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (240, 1))
        a = cv2.merge([ramp] * 3)                            # brightness rising left to right...
        cv2.circle(a, (60, 80), 40, (0, 0, 0), -1)
        other = np.ascontiguousarray(a[:, ::-1])           # ...and the mirror image: falling
        self.assertTrue(stills.near_duplicate(stills.dhash(a), stills.dhash(cv2.GaussianBlur(a, (5, 5), 0))))
        self.assertFalse(stills.near_duplicate(stills.dhash(a), stills.dhash(other)))

    def test_choose_by_score_limits_clips_and_duplicates(self):
        c = [{"clip": "a", "score": 9, "hash": 0b1}, {"clip": "a", "score": 8, "hash": 0xFFFF},
             {"clip": "b", "score": 7, "hash": 0b11},          # 1 bit from the first: a near-duplicate
             {"clip": "c", "score": 6, "hash": 0xFFFFFFFF}, {"clip": "d", "score": 5, "hash": 0xF0F0F0F0F0}]
        picked = stills.choose_by_score(c, 3)
        self.assertEqual([p["clip"] for p in picked], ["a", "c", "d"])
        self.assertEqual([p["score"] for p in stills.choose_by_score(c, 2, per_clip=2)], [9, 8])
        # not enough clips: a second photo from the same clip fills the set, but never the near-duplicate
        self.assertEqual([p["score"] for p in stills.choose_by_score(c, 5)], [9, 6, 5, 8])

    def test_valid_picks(self):
        picks = [{"number": 3, "why": "a"}, {"number": 3, "why": "again"}, {"number": 0}, {"number": 99},
                 {"why": "no number"}, {"number": "2", "why": "b"}, {"number": 1}]
        self.assertEqual(stills.valid_picks(picks, k=5, n=2), [(2, "a"), (1, "b")])

    def test_apply_picks_one_per_person(self):
        short = [{"clip": c, "t": t, "score": 10 - i, "hash": 1 << (i * 5)}
                 for i, (c, t) in enumerate([("a", 1), ("b", 2), ("c", 3), ("d", 4), ("e", 5)])]
        result = {"people": [{"label": "fur hat", "numbers": [1, 3]}, {"label": "beanie", "numbers": [2, 4]},
                             {"label": "cap", "numbers": [5]}],
                  "picks": [{"number": 1, "why": "x"}, {"number": 3, "why": "same person again"},
                            {"number": 2, "why": "y"}],
                  "extras": [{"number": 4, "why": "beanie, second look"}]}
        three = stills.apply_picks(short, result, 3)
        self.assertEqual([p["clip"] for p in three], ["a", "b", "e"])   # one each; the cap fills from the scores
        self.assertEqual([p["picked_by"] for p in three], ["claude", "claude", "score"])
        self.assertEqual(three[0]["person"], "fur hat")
        # asked for more photos than there are people: every person once, then second looks in Claude's order
        five = stills.apply_picks(short, result, 5)
        self.assertEqual([p["clip"] for p in five], ["a", "b", "e", "c", "d"])

    def test_apply_picks_ignores_bad_numbers(self):
        short = [{"clip": "a", "t": 1, "score": 5, "hash": 0}, {"clip": "b", "t": 2, "score": 4, "hash": 0xFFFF}]
        result = {"people": [{"label": "x", "numbers": [0, 9, 1]}], "picks": [{"number": 9, "why": ""}], "extras": []}
        self.assertEqual([p["clip"] for p in stills.apply_picks(short, result, 2)], ["a", "b"])

    def test_stamp(self):
        self.assertEqual(stills.stamp(75.25), "01m15-25s")
        self.assertEqual(stills.stamp(4.5), "00m04-50s")


class MotionTests(unittest.TestCase):
    def test_moving_subject_scores_higher_motion(self):
        a = np.zeros((100, 100), np.uint8)
        moved = a.copy()
        moved[40:60, 40:60] = 200
        box = (30, 30, 70, 70)
        self.assertEqual(stills.motion(a, a, a, box), 0.0)
        self.assertGreater(stills.motion(a, moved, a, box), 10)
        # still in either neighbour counts as still: the frame at the top of a gesture
        self.assertEqual(stills.motion(moved, moved, a, box), 0.0)
        self.assertEqual(stills.motion(None, moved, moved, box), 0.0)

    def test_body_box_stays_in_frame(self):
        x0, y0, x1, y1 = stills.body_box((5, 5, 20, 20), 100, 60)
        self.assertEqual((x0, y0), (0, 0))
        self.assertEqual((x1, y1), (55, 60))


class SheetTests(unittest.TestCase):
    def test_contact_sheet_with_and_without_faces(self):
        frames = [texture(seed=i) for i in range(7)]
        boxes = [[0.3, 0.1, 0.3, 0.15]] * 3 + [None] * 4
        sheet = stills.contact_sheet(frames, range(1, 8), boxes, cols=4, tile_w=100)
        tile_h = int(480 * 100 / 270) + 100
        self.assertEqual(sheet.size, (4 * 106, 2 * (tile_h + 6)))
        small = stills.contact_sheet(frames[:2], [1, 2], cols=6, tile_w=100)
        self.assertEqual(small.size[0], 2 * 106)


class VideoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_frame_size_and_keyframes(self):
        v = make_video(self.dir / "a.mp4")
        self.assertEqual(stills.frame_size(v, 240), (136, 240))
        keys = stills.keyframe_times(v)
        self.assertEqual(len(keys), 8)                       # 48 frames, one keyframe every 6
        self.assertAlmostEqual(keys[1] - keys[0], 0.5, places=2)

    def test_stream_frames(self):
        v = make_video(self.dir / "a.mp4")
        frames = list(stills.stream_frames(v, 240, None, keyframes=True))
        self.assertEqual(len(frames), 8)
        self.assertEqual(frames[0].shape, (240, 136, 3))
        window = list(stills.stream_frames(v, 240, None, start=1.0, length=1.0, fps=6))
        self.assertEqual(len(window), 6)

    def test_scan_uses_keyframes_or_falls_back(self):
        v = make_video(self.dir / "a.mp4")
        rows = stills.scan(v, None, every=1.0)
        self.assertEqual([r["t"] for r in rows], [0.0, 1.0, 2.0, 3.0])
        sparse = make_video(self.dir / "b.mp4", keyint=48)  # one keyframe: decode at the asked rate instead
        self.assertEqual(len(stills.scan(sparse, None, every=1.0)), 4)

    def test_scan_cache(self):
        v = make_video(self.dir / "a.mp4", seconds=2)
        first = stills.cached_scan(v, None, 1.0, self.dir / "scan")
        self.assertTrue((self.dir / "scan" / "a.mp4.json").exists())
        with mock.patch.object(stills, "scan", side_effect=AssertionError("should use the cache")):
            self.assertEqual(stills.cached_scan(v, None, 1.0, self.dir / "scan"), first)
        with mock.patch.object(stills, "scan", return_value=[]) as fresh:   # a different setting scans again
            stills.cached_scan(v, "x.cube", 1.0, self.dir / "scan")
        fresh.assert_called_once()

    def test_refine_finds_the_sharp_frame(self):
        # Sharp pattern for the first half second, heavily blurred after: the close look should stay early.
        sharp = self.dir / "sharp.mp4"
        make_video(sharp, seconds=2)
        blurred = self.dir / "mixed.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(sharp), "-vf",
                        "gblur=sigma=8:enable='gte(t,0.5)'", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(blurred)],
                       check=True)
        best = stills.refine(str(blurred), 1.0, None, span=1.0, fps=8)
        self.assertLess(best["t"], 0.5)
        self.assertIn("motion", best)

    def test_find_videos_skips_long_recordings(self):
        make_video(self.dir / "a.mp4", seconds=2)
        make_video(self.dir / "b.MOV", seconds=2)
        (self.dir / "notes.txt").write_text("x")
        (self.dir / "._a.mp4").write_text("mac sidecar")
        self.assertEqual([Path(v).name for v in stills.find_videos([self.dir], 20)], ["a.mp4", "b.MOV"])
        with mock.patch.object(stills, "duration", lambda p: 3600 if p.endswith("b.MOV") else 2):
            self.assertEqual([Path(v).name for v in stills.find_videos([self.dir], 20)], ["a.mp4"])
            self.assertEqual(len(stills.find_videos([self.dir], 0)), 2)

    def _run(self, **kw):
        for i in range(3):
            make_video(self.dir / f"clip{i}.mp4", seconds=3, pattern=["testsrc2", "rgbtestsrc", "smptebars"][i])
        return stills.run([self.dir], self.dir / "out", n=2, log="none", **kw)

    def test_run_without_claude(self):
        saved = self._run(use_llm=False)
        out = self.dir / "out"
        self.assertEqual(len(saved), 2)
        self.assertEqual(len({s["clip"] for s in saved}), 2)            # one per clip
        for s in saved:
            self.assertTrue((out / s["file"]).exists())
            self.assertEqual(s["size"], [270, 480])                     # full resolution
            self.assertEqual(s["picked_by"], "score")
            self.assertEqual(s["color"], "as shot")
        self.assertTrue((out / "contact_sheet.jpg").exists())
        self.assertTrue((out / "_work" / "shortlist.jpg").exists())
        self.assertEqual(json.loads((out / "stills.json").read_text())["stills"], saved)

    def test_run_with_claude_and_top_up(self):
        with mock.patch.object(stills, "pick_with_llm", return_value={"people": [], "picks": [{"number": 2, "why": "eyes open, big smile"}], "extras": []}):
            saved = self._run(use_llm=True)
        self.assertEqual(saved[0]["picked_by"], "claude")
        self.assertEqual(saved[0]["why"], "eyes open, big smile")
        self.assertEqual(saved[1]["picked_by"], "score")              # Claude chose one: topped up to two
        self.assertNotEqual(saved[0]["time"], saved[1]["time"])

    def test_claude_cannot_pick_one_clip_twice(self):
        def two_from_one(sheets, k, n, model=None):
            return {"people": [], "picks": [{"number": i, "why": f"pick {i}"} for i in range(1, k + 1)], "extras": []}

        with mock.patch.object(stills, "pick_with_llm", side_effect=two_from_one):
            saved = self._run(use_llm=True)
        self.assertEqual(len(saved), 2)
        self.assertEqual(len({s["clip"] for s in saved}), 2)          # never two from one clip
        self.assertTrue(all(s["picked_by"] == "claude" for s in saved))

    def test_run_falls_back_when_claude_fails(self):
        with mock.patch.object(stills, "pick_with_llm", side_effect=RuntimeError("no sign-in")):
            saved = self._run(use_llm=True)
        self.assertEqual([s["picked_by"] for s in saved], ["score", "score"])

    def test_slog3_conversion_is_applied(self):
        v = make_video(self.dir / "a.mp4", seconds=2)
        out = stills.run([v], self.dir / "o", n=1, log="slog3", use_llm=False)
        self.assertEqual(out[0]["color"], "S-Log3 converted")
        self.assertTrue(list((self.dir / "o" / "_work").glob("*.cube")))


class CliTests(unittest.TestCase):
    def test_stills_subcommand(self):
        from roughcut import cli

        with mock.patch.object(stills, "main") as m:
            cli.main(["stills", "folder", "-n", "5"])
        m.assert_called_once_with(["folder", "-n", "5"])

    def test_default_output_folder(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "Clips"
            src.mkdir()
            with mock.patch.object(stills, "run") as run:
                stills.main([str(src), "--no-llm", "-n", "3"])
            args = run.call_args[0]
            self.assertEqual(args[1], Path(d) / "Clips_stills")   # next to the footage
            self.assertEqual(args[2], 3)
            self.assertFalse(args[5])


if __name__ == "__main__":
    unittest.main()
