"""Multicam mode tests. The "show" is a synthetic recording: bursts of noise like speech and laughter. The b-cam
clips are pieces of the same sound recorded quieter and noisier (as a camera in the room would), on a different
picture. Claude is not called."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from roughcut import multicam

SR = 8000


def show_sound(seconds, seed=0):
    """Speech-like sound: noise bursts of random length and level with gaps between them."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(seconds * SR), np.float32)
    t = 0.0
    while t < seconds:
        n = int(rng.uniform(0.1, 0.6) * SR)
        i = int(t * SR)
        y[i:i + n] = rng.normal(0, rng.uniform(0.05, 0.4), len(y[i:i + n]))
        t += n / SR + rng.uniform(0.05, 0.5)
    return y


def write_wav(path, y):
    raw = Path(path).with_suffix(".f32")
    raw.write_bytes(y.astype(np.float32).tobytes())
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i",
                    str(raw), str(path)], check=True)
    raw.unlink()


def write_video(path, y, size, color_src):
    wav = Path(path).with_suffix(".wav")
    write_wav(wav, y)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"{color_src}=size={size}:rate=24000/1001", "-i", str(wav), "-shortest", "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    wav.unlink()


def room_copy(y, a, b, seed):
    """What a camera in the room hears of [a, b): quieter, with its own noise."""
    piece = y[int(a * SR):int(b * SR)] * 0.4
    return piece + np.random.default_rng(seed).normal(0, 0.01, len(piece)).astype(np.float32)


class SyncTests(unittest.TestCase):
    def test_finds_each_clip_in_the_right_recording(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a, b = show_sound(120, 1), show_sound(100, 2)
            write_wav(d / "setA.wav", a)
            write_wav(d / "setB.wav", b)
            write_wav(d / "c1.wav", room_copy(a, 30.0, 45.0, 3))
            write_wav(d / "c2.wav", room_copy(b, 61.25, 70.0, 4))
            write_wav(d / "c3.wav", show_sound(12, 9))             # shot during the break: matches nothing
            got = multicam.sync({"A": str(d / "setA.wav"), "B": str(d / "setB.wav")},
                                [str(d / f"c{i}.wav") for i in (1, 2, 3)], d / "work")
            self.assertEqual(got["c1.wav"]["master"], "A")
            self.assertAlmostEqual(got["c1.wav"]["offset"], 30.0, delta=0.02)
            self.assertEqual(got["c2.wav"]["master"], "B")
            self.assertAlmostEqual(got["c2.wav"]["offset"], 61.25, delta=0.02)
            self.assertNotIn("c3.wav", got)
            self.assertTrue((d / "work" / "sync.json").exists())

    def test_weak_match_counts_only_between_its_neighbours(self):
        scores = {"C1": {"A": (10.0, 15.0, 4.0)}, "C2": {"A": (30.0, 5.5, 1.1)}, "C3": {"A": (50.0, 12.0, 3.0)},
                  "C4": {"A": (5.0, 5.5, 1.1)}, "C5": {"A": (80.0, 14.0, 3.0)}}
        durations = {"C1": 10.0, "C2": 10.0, "C3": 10.0, "C4": 10.0, "C5": 10.0}
        got = multicam.place_clips(list(scores), scores, durations)
        self.assertEqual(got["C2"]["by"], "order")                 # 30-40 fits between C1 (10-20) and C3 (50)
        self.assertNotIn("C4", got)                                # 5-15 would be before C3: out of order
        self.assertEqual(got["C1"]["by"], "sound")


class CutTests(unittest.TestCase):
    def cams(self):
        return [{"name": "crowd1", "kind": "crowd", "engaged": True, "from_t": 0.0, "to_t": 30.0, "shift": 5.0,
                 "rows": [{"t": t / 2, "score": 50.0} for t in range(80)]},
                {"name": "comic_b", "kind": "stage", "from_t": 0.0, "to_t": 30.0, "shift": 100.0,
                 "rows": [{"t": 100 + t / 2, "score": 40.0} for t in range(80)]}]

    def test_audience_on_the_laugh_late_in_early_out(self):
        laughs = [{"start": 8.0, "end": 10.5, "score": 5}]
        pieces = multicam.plan_cut(20.0, laughs, [], self.cams())
        crowd = [p for p in pieces if p.get("kind") == "crowd"]
        self.assertEqual(len(crowd), 1)
        self.assertAlmostEqual(crowd[0]["t0"], 8.0 + multicam.CROWD_IN)
        self.assertAlmostEqual(crowd[0]["t1"], 10.5 - multicam.CROWD_OUT)
        self.assertAlmostEqual(crowd[0]["cam_in"], crowd[0]["t0"] + 5.0)   # the real reaction, synced
        self.assertEqual(pieces[0]["angle"], "main")
        self.assertEqual(pieces[0]["t0"], 0.0)
        self.assertEqual(pieces[-1]["t1"], 20.0)
        for x, y in zip(pieces, pieces[1:]):
            self.assertAlmostEqual(x["t1"], y["t0"])

    def test_short_laugh_or_one_at_the_top_stays_on_the_comic(self):
        laughs = [{"start": 0.2, "end": 2.0, "score": 5}, {"start": 8.0, "end": 8.7, "score": 5}]
        pieces = multicam.plan_cut(20.0, laughs, [], self.cams())
        self.assertEqual([p["angle"] for p in pieces], ["main"])

    def test_bcam_comic_angle_between_sentences_on_long_stretches(self):
        pieces = multicam.plan_cut(20.0, [], [2.0, 6.0, 8.5, 12.0, 16.0], self.cams())
        stage = [p for p in pieces if p.get("kind") == "stage"]
        self.assertTrue(stage)
        self.assertIn(stage[0]["t0"], (6.0, 8.5, 12.0))
        self.assertTrue(multicam.BCAM_MIN <= stage[0]["t1"] - stage[0]["t0"] <= multicam.BCAM_MAX)

    def test_unengaged_crowd_not_used(self):
        cams = self.cams()
        cams[0]["engaged"] = False
        pieces = multicam.plan_cut(20.0, [{"start": 8.0, "end": 10.5, "score": 5}], [], cams)
        self.assertFalse([p for p in pieces if p.get("kind") == "crowd"])

    def test_covering(self):
        synced = {"c1": {"master": "A", "offset": 30.0, "duration": 15.0, "path": "c1"},
                  "c2": {"master": "B", "offset": 30.0, "duration": 15.0, "path": "c2"},
                  "c3": {"master": "A", "offset": 80.0, "duration": 15.0, "path": "c3"}}
        got = multicam.covering(40.0, 60.0, "A", synced)
        self.assertEqual([c["name"] for c in got], ["c1"])
        self.assertEqual((got[0]["from_t"], got[0]["to_t"], got[0]["shift"]), (0.0, 5.0, 10.0))


class RunTests(unittest.TestCase):
    def test_end_to_end_without_claude(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            y = show_sound(70, 5)
            write_video(d / "set.mp4", y, "640x360", "testsrc2")
            bcam = d / "bcam"
            bcam.mkdir()
            write_video(bcam / "C0001.mp4", room_copy(y, 12.0, 40.0, 6), "360x640", "smptebars")
            write_video(bcam / "C0002.mp4", show_sound(10, 7), "360x640", "smptebars")
            picks = d / "set_roughcut"
            picks.mkdir()
            (picks / "clips.json").write_text(json.dumps({"source": str(d / "set.mp4"), "clips": [
                {"start": 15.0, "end": 35.0, "title": "Test bit",
                 "laughs": [{"start": 20.0, "end": 22.5, "score": 5, "size": "big"}]}]}))
            (picks / "transcript.json").write_text(json.dumps({"segments": [
                {"id": i, "start": 15.0 + i * 2.5, "end": 17.0 + i * 2.5, "text": "line"} for i in range(8)]}))
            board = d / "board.wav"
            write_wav(board, np.concatenate([np.zeros(3 * SR, np.float32), y]))   # the board started 3 s early
            out = d / "out"
            multicam.run([str(picks)], str(bcam), out, board=str(board), use_llm=False, log="none")
            sync = json.loads((out / "_work" / "sync.json").read_text())["sync"]
            self.assertAlmostEqual(sync["C0001.mp4"]["offset"], 12.0, delta=0.05)
            self.assertNotIn("C0002.mp4", sync)
            self.assertAlmostEqual(multicam.board_shifts(str(board), {"s": str(d / "set.mp4")})["s"], 3.0, delta=0.05)
            plan = json.loads((out / "set_roughcut" / "multicam.json").read_text())
            self.assertEqual(plan[0]["angles"], ["C0001.mp4"])
            self.assertTrue(any(p["angle"] == "C0001.mp4" for p in plan[0]["pieces"]))
            mp4 = out / "set_roughcut" / "01_multicam.mp4"
            info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,codec_type",
                                              "-show_entries", "format=duration", "-of", "json", str(mp4)],
                                             capture_output=True, text=True).stdout)
            v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
            self.assertEqual((v["width"], v["height"]), (1080, 1920))
            self.assertAlmostEqual(float(info["format"]["duration"]), 20.0, delta=0.15)
            script = (out / "set_roughcut" / "resolve_multicam_timelines.py").read_text()
            compile(script, "resolve", "exec")
            self.assertIn("C0001.mp4", script)
            self.assertIn("board.wav", script)


if __name__ == "__main__":
    unittest.main()
