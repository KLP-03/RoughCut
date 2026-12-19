"""Recap mode tests. Songs are synthetic click tracks and clips are tiny ffmpeg test videos; Claude is mocked.
Tests that need the beat tracker skip when librosa isn't installed (pip install -e ".[recap]")."""
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from roughcut import recap

HAS_LIBROSA = importlib.util.find_spec("librosa") is not None


def click_track(path, bpm=120, seconds=40, quiet_until=8.0, sr=22050):
    """A test song: a click on every beat, the first of every four louder, quiet before `quiet_until`."""
    y = np.zeros(int(seconds * sr), np.float32)
    beat = 60 / bpm
    for i, t in enumerate(np.arange(0.5, seconds - 0.2, beat)):
        n = int(t * sr)
        amp = (1.0 if i % 4 == 0 else 0.5) * (0.15 if t < quiet_until else 1.0)
        burst = amp * np.sin(2 * np.pi * 1000 * np.arange(800) / sr) * np.exp(-np.arange(800) / 150)
        y[n:n + 800] += burst.astype(np.float32)
    raw = Path(path).with_suffix(".f32")
    raw.write_bytes(y.tobytes())
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i",
                    str(raw), str(path)], check=True)
    return str(path)


def make_video(path, seconds=6, pattern="testsrc2", size="270x480"):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"{pattern}=size={size}:rate=24:duration={seconds}", "-c:v", "libx264", "-g", "12",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


def fake_song(beats, rms_by_second):
    t = np.arange(0, len(rms_by_second), 0.05)
    return {"beats": beats, "downbeat_phase": 0, "rms_times": t,
            "rms": np.repeat(np.asarray(rms_by_second, float), 20)[:len(t)], "duration": float(len(rms_by_second))}


def clip(name, kind="stage", person=None, energy=3, duration=10.0, score=5.0):
    rows = [{"t": t, "score": score} for t in np.arange(0, duration, 0.5)]
    return {"name": name, "video": name, "kind": kind, "person": person if person is not None else name,
            "energy": energy, "duration": duration, "rows": rows, "windows": {}, "cube": None}


class SongTests(unittest.TestCase):
    def test_downbeat_phase(self):
        strength = [0.4, 0.4, 1.0, 0.4] * 6   # the third beat of each group hits hardest
        self.assertEqual(recap.downbeat_phase(strength), 2)
        self.assertEqual(recap.downbeat_phase([1, 2]), 0)
        self.assertEqual(recap.bar_starts([0, 1, 2, 3, 4, 5, 6, 7, 8], 1), [1, 5])

    def test_section_skips_the_quiet_intro(self):
        beats = list(np.arange(0, 60, 0.5))
        song = fake_song(beats, [0.05] * 12 + [0.4] * 48)    # quiet for 12 seconds, then loud
        start = recap.choose_section(song, 20)
        self.assertGreaterEqual(start, 11.0)
        self.assertLessEqual(start, 14.0)
        self.assertEqual(recap.choose_section(song, 20, start=30.3), 30.0)   # nearest bar start to the asked time

    def test_beats_per_shot(self):
        self.assertEqual(recap.beats_per_shot(0.535, "auto"), 2)    # 112 BPM: about a second is two beats
        self.assertEqual(recap.beats_per_shot(0.3, "auto"), 4)
        self.assertEqual(recap.beats_per_shot(0.535, "bar"), 4)
        self.assertEqual(recap.beats_per_shot(0.535, "beat"), 1)

    def test_cut_grid_lands_on_beats(self):
        beats = [round(0.5 * i, 3) for i in range(80)]
        slots = recap.cut_grid(beats, 5.0, 10.0, 2)
        self.assertEqual(slots[0], (5.0, 7.0))                  # the opener holds a bar
        self.assertTrue(all(a in beats for a, _ in slots))
        self.assertTrue(all(b - a == 1.0 for a, b in slots[1:-1]))
        self.assertEqual(slots[-1][1], 15.0)
        self.assertEqual([b for _, b in slots[:-1]], [a for a, _ in slots[1:]])   # no gaps

    def test_frame_counts_do_not_drift(self):
        bounds = [(10 + i * 0.5357, 10 + (i + 1) * 0.5357) for i in range(200)]
        counts = recap.frame_counts(bounds, 10.0)
        self.assertEqual(sum(counts), round(200 * 0.5357 * recap.FPS))
        self.assertLessEqual(max(counts) - min(counts), 1)


class DropAndHitTests(unittest.TestCase):
    def song(self):
        beats = [round(0.5 * i, 3) for i in range(120)]
        quiet, loud = [0.05] * 10, [0.5] * 50                   # the drop at 10 seconds
        song = fake_song(beats, quiet + loud)
        song["hits"] = [(b, 1.0 if i % 2 == 0 else 0.6) for i, b in enumerate(beats)] + \
                       [(round(b + 0.25, 3), 0.9) for b in beats]          # off-beat snares too
        song["hits"].sort()
        return song

    def test_first_drop_and_lead_in(self):
        song = self.song()
        self.assertEqual(recap.first_drop(song), 10.0)
        s0, drop = recap.plan_section(song, 20)
        self.assertEqual(drop, 10.0)
        self.assertAlmostEqual(drop - s0, recap.LEAD_BEATS * 0.5)
        self.assertEqual(recap.plan_section(song, 20, start=30.2), (30.0, 30.0))
        flat = fake_song(song["beats"], [0.3] * 60)
        self.assertIsNone(recap.first_drop(flat))
        self.assertEqual(recap.plan_section(flat, 20)[0], recap.plan_section(flat, 20)[1])  # no drop: no lead-in

    def test_hit_cuts(self):
        song = self.song()
        cuts = recap.hit_cuts(song, 10.0, 30.0)
        hits = {h for h, _ in song["hits"]}
        self.assertTrue(all(c in hits for c in cuts))                         # every cut on a hit
        lens = np.diff([10.0] + cuts + [30.0])
        self.assertTrue(all(recap.MIN_SHOT - 1e-6 <= x <= recap.MAX_SHOT + 1e-6 for x in lens[:-1]))
        self.assertAlmostEqual(float(lens.mean()), recap.TARGET_SHOT, delta=0.2)

    def test_motion_ignores_camera_shake(self):
        from roughcut import stills

        a = np.zeros((100, 60), np.uint8)
        a[::4] = 120
        person = a.copy()
        person[30:60, 20:40] = 255                                            # only the subject changed
        shake = np.roll(a, 1, axis=0)                                         # the whole frame moved
        box = [0.3, 0.2, 0.3, 0.15]
        self.assertGreater(stills.subject_motion(a, person, box), 10)
        self.assertLess(stills.subject_motion(a, shake, box), 5)
        self.assertEqual(stills.subject_motion(None, a, box), 0.0)

    def test_action_wins_when_equally_sharp(self):
        rows = [{"t": t, "score": 5.0, "move": 20.0 if t >= 6 else 0.0} for t in np.arange(0, 10, 0.5)]
        start, _ = recap.best_window(rows, 10.0, 1.0)
        self.assertGreaterEqual(start, 5.5)


class RollCallTests(unittest.TestCase):
    def test_roll_call(self):
        clips = [clip(f"C{i:02d}", person=f"comic{i}", energy=1 + i % 5) for i in range(20)] + \
                [clip("C99", kind="crowd", person="table")]
        flash = recap.roll_call(clips, 10.0, 11.0)
        fits = int(round(1.0 * recap.FPS)) // recap.FLASH_FRAMES
        self.assertEqual(len(flash), fits)
        self.assertEqual(len({s["person"] for s in flash}), fits)              # one face per comic
        self.assertEqual([s["clip"] for s in flash], sorted(s["clip"] for s in flash))   # in show order
        self.assertEqual((flash[0]["song_start"], flash[-1]["song_end"]), (10.0, 11.0))
        self.assertNotIn("C99", [s["clip"] for s in flash])
        self.assertEqual(recap.roll_call([clip("x", kind="crowd")], 0, 1), [])

    def test_build_edit_structure(self):
        beats = [round(0.5 * i, 3) for i in range(120)]
        song = fake_song(beats, [0.05] * 10 + [0.5] * 50)
        song["hits"] = [(b, 1.0) for b in beats] + [(round(b + 0.25, 3), 0.8) for b in beats]
        song["hits"].sort()
        clips = ([clip("R1", kind="room", person=""), clip("R2", kind="room", person="")]
                 + [clip(f"S{i:02d}", person=f"comic{i % 8}", energy=2 + i % 3) for i in range(30)]
                 + [clip(f"K{i}", kind="crowd", person=f"table{i}") for i in range(6)])
        s0, drop = recap.plan_section(song, 20)
        shots = recap.build_edit(clips, song, s0, drop, 20)
        self.assertEqual([s["kind"] for s in shots[:2]], ["room", "room"])
        flash = [s for s in shots if s["kind"] == "roll call"]
        self.assertTrue(flash)
        self.assertAlmostEqual(flash[-1]["song_end"], drop)                    # the roll call lands on the drop
        self.assertEqual(shots[-1]["kind"], "crowd")
        self.assertEqual([s["song_end"] for s in shots[:-1]], [s["song_start"] for s in shots[1:]])  # gapless
        self.assertAlmostEqual(shots[-1]["song_end"], s0 + 20)
        plain = recap.build_edit(clips, song, s0, drop, 20, flash=False)
        self.assertFalse([s for s in plain if s["kind"] == "roll call"])
        grid = recap.build_edit(clips, song, s0, drop, 20, cut="2beats")
        self.assertTrue(all(abs(s["duration"] - 1.0) < 1e-6 for s in grid[1:-1]))


class ClipTests(unittest.TestCase):
    def test_best_window(self):
        rows = [{"t": t, "score": 9.0 if 4 <= t <= 6 else 2.0} for t in np.arange(0, 10, 0.5)]
        start, score = recap.best_window(rows, 10.0, 1.5)
        self.assertGreaterEqual(start, 3.5)
        self.assertLessEqual(start + 1.5, 6.5)
        self.assertIsNone(recap.best_window(rows, 1.0, 1.5))     # too short
        start2, _ = recap.best_window(rows, 10.0, 1.5, avoid=[(start, start + 1.5)])
        self.assertTrue(start2 + 1.5 <= start - 0.5 or start2 >= start + 2.0)
        self.assertIsNone(recap.best_window(rows, 3.0, 2.0, avoid=[(0.0, 3.0)]))

    def test_apply_tags(self):
        clips = [clip("a"), clip("b"), clip("c")]
        recap.apply_tags(clips, [{"number": 1, "kind": "crowd", "person": "front row", "energy": 9, "note": "x"},
                                 {"number": 2, "kind": "weird", "person": "", "energy": "high"},
                                 {"number": 7, "kind": "room"}, {"kind": "room"}])
        self.assertEqual((clips[0]["kind"], clips[0]["energy"]), ("crowd", 5))
        self.assertEqual((clips[1]["kind"], clips[1]["person"], clips[1]["energy"]), ("stage", "b", 3))
        self.assertEqual(clips[2]["kind"], "stage")

    def test_slot_kinds(self):
        self.assertEqual(recap.slot_kinds(9, True, True),
                         ["room", "stage", "stage", "stage", "crowd", "stage", "stage", "stage", "crowd"])  # ends on a laugh
        self.assertEqual(recap.slot_kinds(4, True, True, rooms=2)[:2], ["room", "room"])
        self.assertEqual(set(recap.slot_kinds(5, False, False)), {"stage"})


class SequenceTests(unittest.TestCase):
    def slots(self, n, length=1.0):
        return [(i * length, (i + 1) * length) for i in range(n)]

    def test_rules(self):
        clips = ([clip(f"s{i}", person=f"comic{i % 4}", energy=2 + i % 3) for i in range(10)]
                 + [clip(f"c{i}", kind="crowd", person="audience") for i in range(3)]
                 + [clip("room", kind="room", person=""), clip("bad", kind="other", energy=5, score=99)])
        shots = recap.sequence(clips, self.slots(12))
        self.assertEqual(len(shots), 12)
        self.assertEqual(shots[0]["kind"], "room")
        self.assertEqual(shots[-1]["kind"], "crowd")                        # the crowd laughing closes it
        self.assertNotIn("bad", [s["clip"] for s in shots])
        self.assertEqual(len({s["clip"] for s in shots}), 12)               # each clip once
        people = [s["person"] for s in shots]
        self.assertTrue(all(a != b or not a for a, b in zip(people, people[1:])))
        self.assertIn("crowd", [s["kind"] for s in shots])
        self.assertEqual([s["song_end"] for s in shots[:-1]], [s["song_start"] for s in shots[1:]])

    def test_people_come_back_but_not_too_soon(self):
        clips = [clip(f"a{i}", person="host", energy=5) for i in range(4)] + [clip(f"b{i}", person=f"c{i}") for i in range(8)]
        shots = recap.sequence(clips, self.slots(12), ["stage"] * 12)
        where = [i for i, s in enumerate(shots) if s["person"] == "host"]
        self.assertGreater(len(where), 1)                                    # a favorite returns...
        self.assertTrue(all(b - a >= recap.REPEAT_GAP for a, b in zip(where, where[1:])))   # ...but not too soon

    def test_fewer_clips_than_shots_reuses_other_moments(self):
        clips = [clip("a", duration=12), clip("b", duration=12)]
        shots = recap.sequence(clips, self.slots(6))
        self.assertEqual(len(shots), 6)
        self.assertEqual([s["song_end"] for s in shots[:-1]], [s["song_start"] for s in shots[1:]])
        by_clip = {}
        for s in shots:
            for a, b in by_clip.get(s["clip"], []):
                self.assertTrue(s["out"] <= a or s["in"] >= b)               # no stretch used twice
            by_clip.setdefault(s["clip"], []).append((s["in"], s["out"]))

    def test_nothing_fits_holds_the_shot_before(self):
        shots = recap.sequence([clip("a", duration=2.0)], self.slots(3))
        self.assertEqual(shots[0]["song_start"], 0)
        self.assertEqual(shots[-1]["song_end"], 3)


@unittest.skipUnless(HAS_LIBROSA, "librosa not installed")
class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.clips = self.dir / "clips"
        self.clips.mkdir()
        for i, p in enumerate(["testsrc2", "rgbtestsrc", "smptebars", "testsrc", "yuvtestsrc"]):
            make_video(self.clips / f"c{i}.mp4", pattern=p)
        self.song = click_track(self.dir / "song.wav")
        self.card = make_video(self.dir / "card.mp4", seconds=2, pattern="smptehdbars", size="1080x1920")

    def tearDown(self):
        self.tmp.cleanup()

    def test_analyze_finds_the_beat(self):
        song = recap.analyze(recap.load_song(self.song))
        self.assertAlmostEqual(song["tempo"], 120, delta=4)
        self.assertAlmostEqual(float(np.median(np.diff(song["beats"]))), 0.5, delta=0.03)
        self.assertGreaterEqual(recap.choose_section(song, 10), 7.0)          # skips the quiet start

    def test_full_run_without_claude(self):
        out = self.dir / "out"
        result = recap.run([self.clips], self.song, out, length=6, end_card=self.card, use_llm=False, log="none")
        shots = result["shots"]
        self.assertGreater(len(shots), 3)
        self.assertEqual(result["info"]["tagged_by"], "score only (no Claude)")
        probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                           "format=duration:stream=codec_type,width,height", "-of", "json",
                                           str(out / "recap.mp4")], capture_output=True, text=True).stdout)
        self.assertAlmostEqual(float(probe["format"]["duration"]), 8.0, delta=0.15)   # 6s of shots + 2s card
        v = [s for s in probe["streams"] if s["codec_type"] == "video"][0]
        self.assertEqual((v["width"], v["height"]), (1080, 1920))
        self.assertTrue(any(s["codec_type"] == "audio" for s in probe["streams"]))
        self.assertTrue((out / "README.md").exists())
        self.assertTrue(list((out / "_work").glob("clips_*.jpg")))

    def test_run_with_claude_labels(self):
        tags = [{"number": 1, "kind": "room", "person": "", "energy": 2, "note": "the sign"},
                {"number": 2, "kind": "crowd", "person": "table", "energy": 5, "note": "laughing"},
                {"number": 3, "kind": "other", "person": "", "energy": 1, "note": "floor"}]
        with mock.patch.object(recap, "tag_with_llm", return_value=tags):
            result = recap.run([self.clips], self.song, self.dir / "o", length=6, use_llm=True, log="none",
                               render_video=False)
        self.assertEqual(result["info"]["tagged_by"], "Claude")
        self.assertEqual(result["shots"][0]["clip"], "c0.mp4")                # the room shot opens
        self.assertNotIn("c2.mp4", [s["clip"] for s in result["shots"]])      # "other" is never used

    def test_claude_failure_falls_back(self):
        with mock.patch.object(recap, "tag_with_llm", side_effect=RuntimeError("offline")):
            result = recap.run([self.clips], self.song, self.dir / "o", length=4, use_llm=True, log="none",
                               render_video=False)
        self.assertEqual(result["info"]["tagged_by"], "score only (no Claude)")
        self.assertTrue(result["shots"])

    def test_song_and_card_in_the_clip_folder_are_not_used_as_shots(self):
        card = make_video(self.clips / "card.mp4", seconds=2, pattern="smptehdbars")
        result = recap.run([self.clips], self.song, self.dir / "o", length=4, end_card=card, use_llm=False,
                           log="none", render_video=False)
        self.assertNotIn("card.mp4", [c["name"] for c in result["clips"]])


class CliTests(unittest.TestCase):
    def test_recap_subcommand(self):
        from roughcut import cli

        with mock.patch.object(recap, "main") as m:
            cli.main(["recap", "folder", "--song", "s.mp3"])
        m.assert_called_once_with(["folder", "--song", "s.mp3"])

    def test_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "Clips"
            src.mkdir()
            with mock.patch.object(recap, "run") as run:
                recap.main([str(src), "--song", "x.mp3", "--start", "1:05"])
            args = run.call_args[0]
            self.assertEqual(args[2], Path(d) / "Clips_recap")
            self.assertEqual((args[3], args[4]), (23.0, 65.0))
            self.assertEqual((run.call_args[1]["section"], run.call_args[1]["flash"]), ("drop", True))


if __name__ == "__main__":
    unittest.main()
