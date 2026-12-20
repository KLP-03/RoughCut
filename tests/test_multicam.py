"""Multicam mode tests. The "show" is a synthetic recording: bursts of noise like speech and laughter. The b-cam
clips are pieces of the same sound recorded quieter and noisier (as a camera in the room would), on a different
picture. Claude is not called."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_long_roll_holds_several_sets(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            night = show_sound(300, 21)
            write_wav(d / "set1.wav", night[int(40 * SR):int(100 * SR)])
            write_wav(d / "set2.wav", night[int(150 * SR):int(220 * SR)])
            write_wav(d / "roll.wav", room_copy(night, 20.0, 260.0, 22))     # the b-cam rolled through both
            got = multicam.sync({"1": str(d / "set1.wav"), "2": str(d / "set2.wav")}, [str(d / "roll.wav")],
                                d / "work")["roll.wav"]
            places = {got["master"]: got["offset"], **got.get("also", {})}
            self.assertAlmostEqual(places["1"], -20.0, delta=0.05)          # it started rolling 20 s before set 1
            self.assertAlmostEqual(places["2"], -130.0, delta=0.05)
            cov = multicam.covering(10.0, 30.0, "2", {"roll.wav": got})
            self.assertEqual(cov[0]["shift"], 140.0)                         # set 2 at 10 s = roll at 140 s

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

    def test_laugh_near_the_end_runs_to_the_end(self):
        pieces = multicam.plan_cut(20.0, [{"start": 18.0, "end": 19.9, "score": 5}], [], self.cams())
        self.assertEqual(pieces[-1]["kind"], "crowd")
        self.assertEqual(pieces[-1]["t1"], 20.0)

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

    def test_borrows_a_reaction_when_none_is_synced(self):
        pool = [{"name": "far", "kind": "crowd", "engaged": True, "duration": 10.0, "seen_t": 6.0, "master": "B",
                 "rows": [{"t": t / 2, "score": 50.0} for t in range(20)]},
                {"name": "near", "kind": "crowd", "engaged": True, "duration": 10.0, "seen_t": 4.0, "master": "A",
                 "rows": [{"t": t / 2, "score": 50.0} for t in range(20)]},
                {"name": "comic", "kind": "crowd", "engaged": True, "duration": 10.0, "seen_t": 4.0, "master": "A",
                 "performer": "comic 2", "rows": [{"t": t / 2, "score": 60.0} for t in range(20)]},
                {"name": "short", "kind": "crowd", "engaged": True, "duration": 1.0, "seen_t": 0.5, "master": "A",
                 "rows": [{"t": 0.5, "score": 90.0}]}]
        laughs = [{"start": 5.0, "end": 7.5, "score": 5}, {"start": 12.0, "end": 14.5, "score": 4}]
        used = {}
        pieces = multicam.plan_cut(20.0, laughs, [], [], pool, used, "A")
        crowd = [p for p in pieces if p.get("kind") == "crowd"]
        self.assertEqual(len(crowd), 2)
        self.assertEqual(crowd[0]["angle"], "near")                # the same set's audience first
        self.assertNotEqual(crowd[1]["angle"], crowd[0]["angle"])  # no one reacts twice in a moment
        self.assertNotIn("short", [p["angle"] for p in crowd])
        self.assertFalse(crowd[0]["synced"])
        length = crowd[0]["t1"] - crowd[0]["t0"]
        self.assertTrue(0 <= crowd[0]["cam_in"] <= 4.0 <= crowd[0]["cam_in"] + length)   # around what Claude saw
        self.assertEqual(sum(used.values()), 2)
        # a synced audience shot still wins over a borrowed one
        synced = [{"name": "real", "kind": "crowd", "engaged": True, "from_t": 0.0, "to_t": 20.0, "shift": 1.0,
                   "rows": [{"t": t / 2, "score": 10.0} for t in range(50)]}]
        pieces = multicam.plan_cut(20.0, laughs[:1], [], synced, pool, {}, "A")
        self.assertEqual([p["angle"] for p in pieces if p.get("kind") == "crowd"], ["real"])

    def crowd_shot(self, name, person, energy, laugh=None):
        rows = [{"t": t / 2, "score": 50.0} | ({"laugh": laugh} if laugh is not None else {}) for t in range(20)]
        return {"name": name, "kind": "crowd", "engaged": True, "duration": 10.0, "seen_t": 4.0, "master": "A",
                "person": person, "energy": energy, "rows": rows, "heard": laugh is not None}

    def test_borrowed_reaction_matches_the_laugh(self):
        pool = [self.crowd_shot("grin", "man in cap", 2, 0.05), self.crowd_shot("howl", "woman in leather", 5, 0.8)]
        big = multicam.plan_cut(20.0, [{"start": 8.0, "end": 10.5, "size": "big"}], [], [], pool, {}, "A")
        small = multicam.plan_cut(20.0, [{"start": 8.0, "end": 10.5, "size": "small"}], [], [], pool, {}, "A")
        self.assertEqual([p["angle"] for p in big if p.get("kind")], ["howl"])
        self.assertEqual([p["angle"] for p in small if p.get("kind")], ["grin"])

    def test_same_audience_member_not_in_two_picks_in_a_row(self):
        pool = [self.crowd_shot("w1", "woman in leather", 5), self.crowd_shot("w2", "Woman in  leather", 5),
                self.crowd_shot("m", "man in cap", 3)]
        laugh = [{"start": 8.0, "end": 10.5, "size": "big"}]
        used, last = {}, set()
        names = []
        for _ in range(3):
            pieces = multicam.plan_cut(20.0, laugh, [], [], pool, used, "A", last)
            names.append([p["angle"] for p in pieces if p.get("kind")][0])
            last = {p["who"] for p in pieces if p.get("kind") == "crowd"}
        self.assertEqual(names[0][0], "w")                         # the best match first
        self.assertEqual(names[1], "m")                            # not the same woman (from either clip) next
        self.assertEqual(names[2][0], "w")

    def test_fill_zoom_follows_the_rotation_flag(self):
        with tempfile.TemporaryDirectory() as d:
            flat, turned = Path(d) / "flat.mp4", Path(d) / "turned.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=384x216:rate=24",
                            "-t", "0.5", "-c:v", "libx264", str(flat)], check=True)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-display_rotation", "90", "-i", str(flat),
                            "-c", "copy", str(turned)], check=True)
            self.assertAlmostEqual(multicam.fill_zoom(str(turned)), 5.0)    # 216x384 upright fills 1080x1920 at 5x
            self.assertAlmostEqual(multicam.fill_zoom(str(flat)), 1920 / 216, places=3)

    def test_never_borrows_the_comic_on_stage(self):
        pool = [{"name": "a", "performer": "Comic in grey sweatshirt"}, {"name": "b", "performer": ""},
                {"name": "c", "performer": "host in red"}, {"name": "d", "person": "comic in grey  sweatshirt"}]
        self.assertEqual([c["name"] for c in multicam.borrowable(pool, "comic in grey sweatshirt")], ["b", "c"])
        self.assertEqual([c["name"] for c in multicam.borrowable(pool, "")], ["b", "d"])   # unknown: no performers

    def test_covering(self):
        synced = {"c1": {"master": "A", "offset": 30.0, "duration": 15.0, "path": "c1"},
                  "c2": {"master": "B", "offset": 30.0, "duration": 15.0, "path": "c2"},
                  "c3": {"master": "A", "offset": 80.0, "duration": 15.0, "path": "c3"}}
        got = multicam.covering(40.0, 60.0, "A", synced)
        self.assertEqual([c["name"] for c in got], ["c1"])
        self.assertEqual((got[0]["from_t"], got[0]["to_t"], got[0]["shift"]), (0.0, 5.0, 10.0))


class FollowTests(unittest.TestCase):
    CW = 0.316                                                  # a 9:16 crop of a 16:9 frame

    def test_holds_still_while_the_comic_stays_put(self):
        samples = [(i / 4, 0.48 + 0.02 * ((i % 3) - 1)) for i in range(80)]   # small sways and gestures
        keys = multicam.camera_path(samples, 0.0, 20.0, self.CW)
        self.assertEqual(multicam.moves(keys), 0)
        self.assertAlmostEqual(keys[0][1], 0.48, delta=0.03)

    def test_glides_when_the_comic_walks(self):
        samples = [(i / 4, 0.3 if i < 40 else 0.7) for i in range(80)]         # walks across at 10 s
        keys = multicam.camera_path(samples, 0.0, 20.0, self.CW)
        self.assertAlmostEqual(multicam.path_at(keys, 5.0), 0.3, delta=0.01)
        self.assertAlmostEqual(multicam.path_at(keys, 15.0), 0.7, delta=0.01)
        moving = [t for t in [i / 10 for i in range(200)] if 0.31 < multicam.path_at(keys, t) < 0.69]
        self.assertLessEqual(max(moving) - min(moving), multicam.GLIDE)          # one smooth move, not a jump
        self.assertEqual(multicam.moves(keys), 1)
        self.assertIn(multicam.resting_place(keys), (0.3, 0.7))                  # Resolve: one still framing

    def test_stays_inside_the_frame(self):
        keys = multicam.camera_path([(i / 4, 0.02) for i in range(20)], 0.0, 5.0, self.CW)
        self.assertAlmostEqual(keys[0][1], self.CW / 2, places=3)
        keys = multicam.camera_path([(i / 4, None) for i in range(20)], 0.0, 5.0, self.CW)
        self.assertEqual(keys[0][1], 0.5)

    def test_crop_expression_follows_the_path(self):
        samples = [(i / 4, 0.3 if i < 40 else 0.7) for i in range(80)]
        keys = multicam.camera_path(samples, 2.0, 18.0, self.CW)
        expr = multicam.crop_x_expr(keys, 2.0, 1920, 606)

        with tempfile.TemporaryDirectory() as d:                 # let ffmpeg itself run the expression
            out = Path(d) / "c.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "color=black:size=1920x1080:rate=24000/1001:duration=16", "-vf",
                            f"drawbox=x=0:y=0:w=960:h=1080:color=white:t=fill,crop=606:1080:'{expr}':0,scale=60:108",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
            for t in (2.0, 12.0):                                 # moment time 4 s and 14 s
                px = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(out), "-frames:v", "1",
                                     "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
                white = np.frombuffer(px, np.uint8).reshape(108, 60).mean() / 255
                left = min(max(multicam.path_at(keys, 2.0 + t) * 1920 - 303, 0), 1920 - 606)
                expected = min(max(960 - left, 0), 606) / 606     # how much of the crop is on the white half
                self.assertAlmostEqual(white, expected, delta=0.06)

    def test_no_one_found_on_a_test_pattern(self):
        with tempfile.TemporaryDirectory() as d:
            v = Path(d) / "v.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "smptebars=size=640x360:rate=24", "-t", "2", "-c:v", "libx264", str(v)], check=True)
            got = multicam.track(str(v), 0.0, 2.0, Path(d) / "cache")
            self.assertEqual(len(got), 2 * multicam.TRACK_FPS)
            self.assertTrue(all(x is None for _, x in got))
            self.assertTrue((Path(d) / "cache").exists())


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
            self.assertIn("Audience reactions", script)

    def test_borrowed_reaction_never_shows_the_comic_on_stage(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            y = show_sound(60, 11)
            write_video(d / "set.mp4", y, "640x360", "testsrc2")
            bcam = d / "bcam"
            bcam.mkdir()
            write_video(bcam / "C0001.mp4", room_copy(y, 10.0, 22.0, 12), "360x640", "smptebars")
            write_video(bcam / "C0002.mp4", show_sound(8, 13), "360x640", "rgbtestsrc")
            write_video(bcam / "C0003.mp4", show_sound(8, 14), "360x640", "testsrc")
            picks = d / "set_roughcut"
            picks.mkdir()
            (picks / "clips.json").write_text(json.dumps({"source": str(d / "set.mp4"), "clips": [
                {"start": 15.0, "end": 35.0, "title": "Test bit",
                 "laughs": [{"start": 23.0, "end": 25.5, "score": 5}, {"start": 29.0, "end": 31.5, "score": 4}]}]}))
            tags = [{"number": 1, "kind": "crowd", "person": "guest", "energy": 2, "engaged": False, "performer": ""},
                    {"number": 2, "kind": "crowd", "person": "man", "energy": 5, "engaged": True,
                     "performer": "Comic X"},
                    {"number": 3, "kind": "crowd", "person": "woman", "energy": 3, "engaged": True, "performer": ""},
                    {"number": 4, "kind": "stage", "person": "comic x", "energy": 4, "engaged": False,
                     "performer": ""}]
            seen = {}

            def fake_tags(pages, k, model=None, style=None):
                seen["k"] = k
                return tags

            out = d / "out"
            with mock.patch.object(multicam.recap, "tag_with_llm", fake_tags):
                multicam.run([str(picks)], str(bcam), out, use_llm=True, log="none", render_video=False)
            self.assertEqual(seen["k"], 4)                         # 3 b-cam clips + the main angle of the set
            plan = json.loads((out / "set_roughcut" / "multicam.json").read_text())
            used = [p["angle"] for p in plan[0]["pieces"] if p["angle"] != "main"]
            self.assertIn("C0003.mp4", used)
            self.assertNotIn("C0002.mp4", used)                    # shows the comic who is on stage
            script = (out / "set_roughcut" / "resolve_multicam_timelines.py").read_text()
            resolve_plan = json.loads(script.split('r"""', 1)[1].split('"""', 1)[0])
            imported = {resolve_plan["source"]} | {c["path"] for m in resolve_plan["moments"]
                                                   for c in m["angles"] + m["pieces"]}
            for m in resolve_plan["moments"]:                      # every shot on V1 is a file the script imports
                for p in m["pieces"]:
                    self.assertIn(p["path"], imported)
            self.assertEqual([Path(r["path"]).name for r in resolve_plan["reactions"]], ["C0003.mp4"])
            self.assertEqual(len(resolve_plan["moments"][0]["pieces"]), len(plan[0]["pieces"]))   # no reframe cuts


if __name__ == "__main__":
    unittest.main()
