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


class VarietyTests(unittest.TestCase):
    def test_hit_cuts_vary_with_the_seed(self):
        beats = [round(0.5 * i, 3) for i in range(120)]
        song = fake_song(beats, [0.5] * 60)
        song["hits"] = sorted([(b, 1.0) for b in beats] + [(round(b + 0.25, 3), 0.8) for b in beats])
        a = recap.hit_cuts(song, 10, 30, rng=np.random.default_rng(1))
        b = recap.hit_cuts(song, 10, 30, rng=np.random.default_rng(2))
        self.assertNotEqual(a, b)
        self.assertEqual(a, recap.hit_cuts(song, 10, 30, rng=np.random.default_rng(1)))


class BeatAndSnareTests(unittest.TestCase):
    def test_beat_and_snare_only(self):
        beats = [round(0.5 * i, 3) for i in range(40)]
        song = fake_song(beats, [0.5] * 20)
        song["hits"] = sorted([(b, 1.0) for b in beats]                                   # kick on the beat
                              + [(round(b + 0.25, 3), 0.9) for b in beats[::2]]              # snare off-beat accents
                              + [(round(b + 0.125, 3), 0.4) for b in beats]                  # busy, lighter hi-hat 16ths
                              + [(round(b + 0.25, 3), 0.3) for b in beats[1::2]])            # ghost notes
        places = recap.beat_and_snare(song, 2.0, 12.0)
        times = [t for t, _ in places]
        self.assertTrue(all(round(t % 0.5, 3) in (0.0, 0.25) for t in times))             # no hi-hats or ghosts
        snares = [t for t in times if round(t % 0.5, 3) == 0.25]
        self.assertTrue(snares)
        self.assertTrue(all(round((t - 0.25) % 1.0, 3) == 0.0 for t in snares))         # only the strong ones
        cuts = recap.hit_cuts(song, 2.0, 12.0, rng=np.random.default_rng(4))
        self.assertTrue(set(cuts) <= set(times))
        on_beat = sum(round(c % 0.5, 3) == 0.0 for c in cuts)
        self.assertGreater(on_beat, len(cuts) / 2)                                       # mostly the beat...
        self.assertGreater(len(cuts) - on_beat, 0)                                       # ...moving to the snare


    def test_swung_snares(self):
        beats = [round(0.6 * i, 3) for i in range(40)]
        song = fake_song(beats, [0.5] * 24)
        song["hits"] = sorted([(b, 1.0) for b in beats] + [(round(b + 0.2, 3), 0.9) for b in beats]  # a third in
                              + [(round(b + 0.4, 3), 0.85) for b in beats]                           # two thirds in
                              + [(round(b + 0.1, 3), 0.3) for b in beats])                          # light hats
        times = [t for t, _ in recap.beat_and_snare(song, 2.0, 20.0)]
        offs = {round((t % 0.6) / 0.6, 2) for t in times}
        self.assertTrue({0.33, 0.67} <= offs)                                         # snares where they fall
        self.assertNotIn(0.17, offs)                                                  # not the light hats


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
        self.assertGreaterEqual(lens[-1], recap.FINAL_SHOT)                   # the closing shot holds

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


class TalkAndLaughTests(unittest.TestCase):
    def rows(self, talk_from=None, laugh_at=None, n=20):
        rows = []
        for t in np.arange(0, n * 0.5, 0.5):
            rows.append({"t": float(t), "score": 5.0, "move": 0.0,
                         "speech": 0.9 if talk_from is not None and t >= talk_from else 0.05,
                         "laugh": 0.9 if laugh_at is not None and abs(t - laugh_at) < 0.6 else 0.0})
        return rows

    def test_stage_shots_need_talking(self):
        start, value = recap.best_window(self.rows(talk_from=5.0), 10.0, 1.0, mode="stage")
        self.assertGreaterEqual(start, 4.75)                                   # only where the comic is talking
        _, silent = recap.best_window(self.rows(), 10.0, 1.0, mode="stage")
        self.assertLess(silent, value - 3)                                     # a silent clip scores far lower

    def test_punch_ends_on_the_laugh(self):
        rows = self.rows(talk_from=0.0, laugh_at=6.0)
        start, _ = recap.best_window(rows, 10.0, 1.0, mode="punch")
        self.assertTrue(4.5 <= start + 1.0 <= 6.5)                             # the shot ends as the laugh hits

    def test_crowd_on_the_laugh(self):
        start, _ = recap.best_window(self.rows(laugh_at=7.0), 10.0, 1.0, mode="crowd")
        self.assertTrue(6.0 <= start <= 7.5)

    def test_reaction_follows_a_punchline(self):
        comic = clip("S1", person="comic")
        comic["rows"] = self.rows(talk_from=0.0, laugh_at=6.0)
        other = clip("S2", person="other")
        other["rows"] = self.rows(talk_from=0.0)
        crowd = clip("K1", kind="crowd", person="table")
        crowd["rows"] = self.rows(laugh_at=3.0)
        shots = recap.sequence([comic, other, crowd], [(0, 1), (1, 2), (2, 3)], ["stage", "stage", "crowd"])
        self.assertEqual([s["clip"] for s in shots], ["S2", "S1", "K1"])
        self.assertGreater(shots[1]["laugh_at_end"], 0.5)
        self.assertGreater(shots[1]["talking"], 0.5)

    def test_attach_audio_and_loudness(self):
        rows = [{"t": 0.0}, {"t": 1.0}, {"t": 2.0}]
        recap.attach_audio(rows, {"t": [0.5, 1.0, 1.5], "speech": [0.1, 0.8, 0.3], "laugh": [0, 0.5, 0]})
        self.assertEqual([r["speech"] for r in rows], [0.1, 0.8, 0.3])
        bare = [{"t": 0.0}]
        recap.attach_audio(bare, {"t": [], "speech": [], "laugh": []})
        self.assertEqual((bare[0]["speech"], bare[0]["laugh"]), (1.0, 0.0))     # no audio: not held against it
        rate = 16000
        quiet = np.random.default_rng(0).normal(0, 0.005, rate * 3)
        loud = np.random.default_rng(1).normal(0, 0.2, rate * 3)
        a = recap.loudness_audio(np.concatenate([quiet, loud]).astype(np.float32), rate)
        first = np.mean([x for t, x in zip(a["t"], a["speech"]) if t < 2.5])
        last = np.mean([x for t, x in zip(a["t"], a["speech"]) if t > 3.5])
        self.assertGreater(last, first + 0.5)
        self.assertEqual(set(a["laugh"]), {0.0})


class HandoffTests(unittest.TestCase):
    def test_candidates_and_marks(self):
        two = clip("A")
        two["rows"][6]["faces"] = 2
        solo = clip("B")
        crowd = clip("C", kind="crowd")
        cands = recap.handoff_candidates([solo, two, crowd])
        self.assertEqual([(c["name"], t) for c, t in cands], [("A", two["rows"][6]["t"]), ("B", 0.6)])
        n = recap.mark_handoffs(cands, [{"number": 1, "note": "host hugs the comic"}, {"number": 9, "note": "x"}])
        self.assertEqual(n, 1)
        self.assertEqual((two["handoff_t"], two["handoff_note"]), (3.0, "host hugs the comic"))
        self.assertNotIn("handoff_t", solo)

    def test_place_handoffs(self):
        kinds = ["stage"] * 30
        placed = recap.place_handoffs(kinds, available=5)
        spots = [i for i, k in enumerate(placed) if k == "handoff"]
        self.assertEqual(len(spots), 2)                                       # about one every dozen shots
        self.assertTrue(all(0 < i < 29 for i in spots))
        self.assertEqual(recap.place_handoffs(kinds, available=0), kinds)
        self.assertEqual(recap.place_handoffs(["stage"] * 60, 9).count("handoff"), recap.MAX_HANDOFFS)

    def test_handoff_shot_contains_the_moment(self):
        host = clip("H", person="host", duration=12.0)
        host["handoff_t"], host["handoff_note"] = 8.0, "handshake"
        others = [clip(f"S{i}", person=f"comic{i}") for i in range(6)]
        shots = recap.sequence(others + [host], [(i, i + 1) for i in range(6)],
                               ["stage", "stage", "handoff", "stage", "stage", "stage"])
        h = shots[2]
        self.assertEqual((h["clip"], h["kind"], h["note"]), ("H", "handoff", "handshake"))
        self.assertTrue(h["in"] - 0.25 <= 8.0 <= h["out"] + 0.25)


class AngleRunTests(unittest.TestCase):
    def framed(self, name, person, size, duration=10.0):
        c = clip(name, person=person, duration=duration)
        for r in c["rows"]:
            r.update(face=True, face_h=size, speech=0.9)
        return c

    def test_same_moment_from_other_angles(self):
        wide = self.framed("C10", "comic A", 0.10)
        close = self.framed("C11", "comic A", 0.25)
        same = self.framed("C12", "comic A", 0.11)                  # same framing as the wide: not another angle
        far = self.framed("C20", "comic A", 0.30)                   # another moment, later in the show
        other = self.framed("C13", "comic B", 0.3)
        fill = [self.framed(f"D{i}", f"comic {i}", 0.15) for i in range(4)]
        base = [dict(clip=c["name"], video=c["video"], cube=None, kind="stage", person=c["person"], energy=3,
                     note="", song_start=i, song_end=i + 1, duration=1, **{"in": 0.5}, out=1.5)
                for i, c in enumerate([wide] + fill)]
        runs = recap.angle_runs(base, [wide, close, same, far, other] + fill, rng=None)
        self.assertEqual([s["clip"] for s in runs[:2]], ["C10", "C11"])   # the wide, then the close of the moment
        self.assertIn("another angle", runs[1]["note"])
        self.assertEqual(len({s["clip"] for s in runs}), len(runs))        # still each clip once

    def test_after_a_handoff_comes_whoever_was_brought_on(self):
        host = self.framed("C30", "host", 0.12)
        comic = self.framed("C31", "new comic", 0.2)
        fill = [self.framed(f"D{i}", f"comic {i}", 0.15) for i in range(3)]
        base = [dict(clip=c["name"], video=c["video"], cube=None, kind=k, person=c["person"], energy=3, note="",
                     song_start=i, song_end=i + 1, duration=1, **{"in": 0.5}, out=1.5)
                for i, (c, k) in enumerate([(host, "handoff")] + [(f, "stage") for f in fill])]
        runs = recap.angle_runs(base, [host, comic] + fill, rng=None)
        self.assertEqual(runs[1]["clip"], "C31")

    def test_runs_and_handoffs_only_when_the_style_asks(self):
        kinds = ["stage"] * 30
        self.assertEqual(recap.place_handoffs(kinds, available=5, most=0), kinds)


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
        recap.apply_tags(clips, [{"number": 1, "kind": "crowd", "person": "front row", "energy": 9, "note": "x",
                                  "laughing": True, "performer": False, "full": 4},
                                 {"number": 2, "kind": "weird", "person": "", "energy": "high"},
                                 {"number": 7, "kind": "room"}, {"kind": "room"}])
        self.assertEqual((clips[0]["kind"], clips[0]["energy"]), ("crowd", 5))
        self.assertEqual((clips[1]["kind"], clips[1]["person"], clips[1]["energy"]), ("stage", "b", 3))
        self.assertEqual(clips[2]["kind"], "stage")

    def test_crowd_must_laugh_and_be_guests(self):
        clips = [clip("a"), clip("b"), clip("c")]
        recap.apply_tags(clips, [
            {"number": 1, "kind": "crowd", "person": "t1", "energy": 4, "laughing": True, "performer": False, "full": 5},
            {"number": 2, "kind": "crowd", "person": "t2", "energy": 4, "laughing": False, "performer": False, "full": 5},
            {"number": 3, "kind": "crowd", "person": "fur hat", "energy": 4, "laughing": True, "performer": "fur hat",
             "full": 3}])
        self.assertEqual([c["kind"] for c in clips], ["crowd", "other", "crowd"])
        self.assertIn("nobody visibly engaged", clips[1]["note"])
        self.assertEqual((clips[0]["performer"], clips[2]["performer"]), ("", "fur hat"))   # kept, but marked
        self.assertEqual(clips[0]["full"], 5)

    def test_worship_counts_as_engaged(self):
        clips = [clip("w")]
        recap.apply_tags(clips, [{"number": 1, "kind": "crowd", "person": "front rows", "energy": 4, "engaged": True,
                                  "performer": "", "full": 4, "note": "hands raised, eyes closed"}])
        self.assertEqual(clips[0]["kind"], "crowd")
        silent = [{"t": float(t), "score": 5.0, "laugh": 0.0} for t in np.arange(0, 10, 0.5)]
        self.assertIsNotNone(recap.best_window(silent, 10.0, 1.0, mode="crowd"))   # no laugh needed to be usable
        self.assertIn("eyes closed in worship", recap.TAG_PROMPT)

    def test_direction_reaches_claude(self):
        style = {"prompt": "worship night, focus on the worship leader", "favor": ["hands raised"],
                 "avoid": ["empty seats"], "notes": "warm and reverent"}
        text = recap.direction_text(style)
        for bit in ("worship leader", "hands raised", "empty seats", "warm and reverent"):
            self.assertIn(bit, text)
        self.assertEqual(recap.direction_text(None), "")

    def test_style_shapes_the_edit(self):
        self.assertEqual(recap.slot_kinds(6, False, True, crowd_every=0, end_on="stage"), ["stage"] * 6)
        self.assertEqual(recap.slot_kinds(4, True, True, end_on="room")[-1], "room")
        beats = [round(0.5 * i, 3) for i in range(80)]
        song = fake_song(beats, [0.5] * 40)
        song["hits"] = sorted([(round(b + 0.25, 3), 1.0) for b in beats])       # only off-beat hits
        on_beat = recap.hit_cuts(song, 5, 20, style={"on_hits": False, "target": 2.0, "min_shot": 1.0, "max_shot": 3.0})
        self.assertTrue(all(c in beats for c in on_beat))
        self.assertTrue(all(1.0 <= b - a <= 3.0 for a, b in zip([5] + on_beat, on_beat)))

    def test_crowd_gaps_vary_and_never_alternate(self):
        rng = np.random.default_rng(3)
        kinds = recap.slot_kinds(40, False, True, crowd_every=3, rng=rng)
        where = [i for i, k in enumerate(kinds) if k == "crowd"]
        gaps = [b - a for a, b in zip(where, where[1:])]
        self.assertGreater(len(set(gaps[:-1])), 1)                             # not a fixed rhythm
        self.assertTrue(all(g >= 3 for g in gaps))                             # at least two stage shots between
        self.assertGreaterEqual(max(gaps[:-1]) - min(gaps[:-1]), 2)            # a real spread, not 5, 5, 5, 4
        wide = recap.slot_kinds(80, False, True, crowd_every=6, rng=np.random.default_rng(5))
        spots = [i for i, k in enumerate(wide) if k == "crowd"]
        self.assertLessEqual(max(b - a for a, b in zip(spots, spots[1:])), 10)  # never a long stretch without one
        alternating = recap.slot_kinds(10, False, True, crowd_every=1)
        self.assertNotIn(["crowd", "stage", "crowd"],
                         [alternating[i:i + 3] for i in range(len(alternating) - 2)])

    def test_crowd_uses_the_moment_claude_saw(self):
        rows = [{"t": float(t), "score": 5.0, "laugh": 0.9 if t >= 6 else 0.4} for t in np.arange(0, 10, 0.25)]
        start, _ = recap.best_window(rows, 10.0, 1.0, mode="crowd", seen=2.0)
        self.assertTrue(start - 0.25 <= 2.0 <= start + 1.25)                   # around the frame Claude judged

    def test_limit_crowd(self):
        kinds = ["room", "stage", "crowd", "stage", "crowd", "stage", "crowd", "stage", "crowd"]
        two = recap.limit_crowd(kinds, 2)
        self.assertEqual(two.count("crowd"), 2)
        self.assertEqual(two[-1], "crowd")                                     # the closing laugh stays
        self.assertEqual(recap.limit_crowd(kinds, 0).count("crowd"), 0)
        self.assertEqual(recap.limit_crowd(kinds, 9), kinds)

    def test_slot_kinds(self):
        self.assertEqual(recap.slot_kinds(9, True, True),
                         ["room", "stage", "stage", "stage", "crowd", "stage", "stage", "stage", "crowd"])  # ends on a laugh
        self.assertEqual(recap.slot_kinds(4, True, True, rooms=2)[:2], ["room", "room"])
        self.assertEqual(set(recap.slot_kinds(5, False, False)), {"stage"})


class SequenceTests(unittest.TestCase):
    def slots(self, n, length=1.0):
        return [(i * length, (i + 1) * length) for i in range(n)]

    def test_rules(self):
        clips = ([clip(f"s{i}", person=f"comic{i % 10}", energy=2 + i % 3) for i in range(10)]
                 + [clip(f"c{i}", kind="crowd", person=f"table {i}") for i in range(3)]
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

    def test_everyone_gets_a_turn_and_repeats_keep_their_distance(self):
        clips = [clip(f"a{i}", person="host", energy=5) for i in range(4)] + [clip(f"b{i}", person=f"c{i}") for i in range(9)]
        shots = recap.sequence(clips, self.slots(14), ["stage"] * 14)
        people = [s["person"] for s in shots]
        self.assertEqual(set(people), {"host"} | {f"c{i}" for i in range(9)})   # all ten get in
        for who in set(people):
            where = [i for i, p in enumerate(people) if p == who]
            self.assertTrue(all(b - a >= recap.REPEAT_GAP for a, b in zip(where, where[1:])))

    def test_guests_dont_repeat_when_others_will_do(self):
        stage = [clip(f"S{i:02d}", person=f"comic{i}") for i in range(12)]
        crowd = [clip("K1", kind="crowd", person="leather jacket", energy=5),
                 clip("K2", kind="crowd", person="leather jacket", energy=5),
                 clip("K3", kind="crowd", person="table by the bar", energy=2)]
        kinds = ["stage", "stage", "crowd"] + ["stage"] * 8 + ["crowd"]
        shots = recap.sequence(stage + crowd, self.slots(12), kinds)
        guests = [s["person"] for s in shots if s["kind"] == "crowd"]
        self.assertEqual(len(guests), len(set(guests)))                      # two different sets of faces

    def test_seed_gives_a_different_take(self):
        clips = [clip(f"S{i:02d}", person=f"comic{i}", energy=3) for i in range(30)]
        one = recap.sequence(clips, self.slots(10), rng=np.random.default_rng(1))
        again = recap.sequence([dict(c, windows={}) for c in clips], self.slots(10), rng=np.random.default_rng(1))
        other = recap.sequence([dict(c, windows={}) for c in clips], self.slots(10), rng=np.random.default_rng(2))
        self.assertEqual([s["clip"] for s in one], [s["clip"] for s in again])
        self.assertNotEqual([s["clip"] for s in one], [s["clip"] for s in other])

    def test_arrive_late_leave_early(self):
        # a laugh from 3 to 7 seconds: the crowd shot sits inside it, never on its start or end
        rows = [{"t": float(t), "score": 5.0, "laugh": 0.9 if 3.0 <= t <= 7.0 else 0.0}
                for t in np.arange(0, 10, 0.25)]
        start, _ = recap.best_window(rows, 10.0, 1.5, mode="crowd")
        self.assertGreater(start, 3.0)
        self.assertLess(start + 1.5, 7.0)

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
        result = recap.run([self.clips], self.song, out, length=6, end_card=self.card, use_llm=False, log="none",
                           use_panns=False)
        self.assertEqual(result["info"]["audio_by"], "loudness")
        self.assertTrue(list((out / "_work" / "scan").glob("*.audio.json")))   # cached for reruns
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
        tags = [{"number": 1, "kind": "room", "person": "", "energy": 2, "note": "the sign", "laughing": False,
                 "performer": False, "full": 3},
                {"number": 2, "kind": "crowd", "person": "table", "energy": 5, "note": "laughing", "laughing": True,
                 "performer": False, "full": 5},
                {"number": 3, "kind": "other", "person": "", "energy": 1, "note": "floor", "laughing": False,
                 "performer": False, "full": 1},
                {"number": 4, "kind": "crowd", "person": "comic in seat", "energy": 5, "note": "", "laughing": True,
                 "performer": "c4.mp4", "full": 5}]
        with mock.patch.object(recap, "tag_with_llm", return_value=tags):
            result = recap.run([self.clips], self.song, self.dir / "o", length=6, use_llm=True, log="none",
                               render_video=False, use_panns=False)
        self.assertEqual(result["info"]["tagged_by"], "Claude")
        self.assertEqual(result["shots"][0]["clip"], "c0.mp4")                # the room shot opens
        self.assertNotIn("c2.mp4", [s["clip"] for s in result["shots"]])      # "other" is never used
        self.assertEqual(result["shots"][-1]["clip"], "c1.mp4")              # the guests' laugh closes, not the comic's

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
                recap.main([str(src), "--song", "x.mp3", "--start", "1:05", "--reference", "a.mp4",
                            "--reference", "b.mp4", "use its roll call", "--prompt", "worship night"])
            args = run.call_args[0]
            self.assertEqual(args[2], Path(d) / "Clips_recap")
            self.assertEqual((args[3], args[4]), (23.0, 65.0))
            self.assertEqual((run.call_args[1]["section"], run.call_args[1]["flash"]), ("drop", True))
            self.assertEqual(run.call_args[1]["references"], [["a.mp4"], ["b.mp4", "use its roll call"]])
            self.assertEqual(run.call_args[1]["prompt"], "worship night")
            self.assertFalse(run.call_args[1]["roll_call"])
            self.assertIsNone(run.call_args[1]["crowd_share"])



class FrameRateAndStoryTests(unittest.TestCase):
    def test_frame_rate_with_extra_ffprobe_output(self):
        from unittest import mock
        outs = ["60000/1001\n\n", "60000/1001\nDisplay Matrix,rotation=90\n", "0/0\n24000/1001\n", "garbage\n"]
        want = [60000 / 1001, 60000 / 1001, 24000 / 1001, recap.FPS]
        for out, w in zip(outs, want):
            with mock.patch.object(recap.subprocess, "run", return_value=mock.Mock(stdout=out)):
                self.assertAlmostEqual(recap.video_fps("x.mp4"), w)

    def test_story_order_follows_when_each_clip_was_filmed(self):
        def clip(name, at, kind="stage"):
            return {"name": name, "video": name, "kind": kind, "shot_at": at, "duration": 6.0, "energy": 3,
                    "rows": [{"t": t / 2, "score": 10.0, "move": 1.0, "speech": 0.6, "laugh": 0.0} for t in range(13)],
                    "windows": {}, "person": name}
        clips = [clip("late", 300.0), clip("early", 100.0, "room"), clip("middle", 200.0, "crowd"),
                 clip("later", 400.0)]
        slots = [(0.0, 0.8), (0.8, 1.6), (1.6, 2.4), (2.4, 3.2)]
        free = recap.sequence(clips, slots, rng=np.random.default_rng(1), style={"story_order": False})
        story = recap.sequence(clips, slots, rng=np.random.default_rng(1), style={"story_order": True})
        self.assertEqual(sorted(s["clip"] for s in free), sorted(s["clip"] for s in story))   # the same shots...
        self.assertEqual([s["clip"] for s in story], ["early", "middle", "late", "later"])     # ...in filmed order
        for s in story:
            self.assertLessEqual(s["out"], 6.0)

if __name__ == "__main__":
    unittest.main()


class FakeResolve:
    """Just enough of DaVinci Resolve's scripting API to run the recap script and see what it builds."""

    class Item:
        def __init__(self, path):
            self.path = path

        def GetClipProperty(self, key):
            return self.path if key == "File Path" else ""

    class Placed:
        def __init__(self, info):
            self.info = info
            self.lut = None

        def GetDuration(self):
            return self.info["endFrame"] - self.info["startFrame"] + 1

        def SetLUT(self, node, path):
            self.lut = (node, path)
            return True

    def __init__(self):
        self.appended, self.markers, self.settings, self.imported = [], [], {}, []
        fake = self

        class Folder:
            def __init__(self, name):
                self.name = name

            def GetName(self):
                return self.name

            def GetSubFolderList(self):
                return []

            def GetClipList(self):
                return []

        class Timeline:
            def GetName(self):
                return "test recap"

            def GetStartFrame(self):
                return 86400

            def SetSetting(self, k, v):
                fake.settings[k] = v
                return True

            def AddMarker(self, frame, color, name, note, dur):
                fake.markers.append((frame, color, name))
                return True

        class Pool:
            def GetRootFolder(self):
                return Folder("root")

            def AddSubFolder(self, parent, name):
                return Folder(name)

            def SetCurrentFolder(self, f):
                return True

            def ImportMedia(self, paths):
                fake.imported += paths
                return [FakeResolve.Item(p) for p in paths]

            def CreateEmptyTimeline(self, name):
                return Timeline()

            def AppendToTimeline(self, infos):
                placed = [FakeResolve.Placed(i) for i in infos]
                fake.appended += placed
                return placed

        class Project:
            def GetMediaPool(self):
                return Pool()

            def SetCurrentTimeline(self, t):
                return True

        class PM:
            def GetCurrentProject(self):
                return Project()

        self.pm = PM()

    def GetProjectManager(self):
        return self.pm


class ResolveTests(unittest.TestCase):
    def test_script_builds_the_timeline(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            a = make_video(d / "a.mp4", seconds=4)
            b = make_video(d / "b.mp4", seconds=4)
            card = make_video(d / "card.mp4", seconds=2)
            song = click_track(d / "song.wav", seconds=20)
            cube = d / "x.cube"
            cube.write_text("LUT_3D_SIZE 2\n" + "0 0 0\n" * 8)
            shots = [{"song_start": 5.0, "song_end": 6.0, "video": a, "in": 1.0, "kind": "room", "person": "",
                      "clip": "a.mp4", "cube": str(cube)},
                     {"song_start": 6.0, "song_end": 6.5, "video": b, "in": 2.0, "kind": "crowd", "person": "table",
                      "clip": "b.mp4", "cube": None},
                     {"song_start": 6.5, "song_end": 8.0, "video": a, "in": 2.0, "kind": "stage", "person": "comic",
                      "clip": "a.mp4", "cube": str(cube)}]
            info = {"song": song, "song_start": 5.0, "drop": 6.0, "end_card": card, "end_card_len": 2.0,
                    "beats": [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]}
            path = recap.write_resolve_script(shots, info, d, str(cube))
            fake = FakeResolve()
            exec(compile(path.read_text(), str(path), "exec"), {"resolve": fake})
            video = [p for p in fake.appended if p.info["mediaType"] == 1]
            audio = [p for p in fake.appended if p.info["mediaType"] == 2]
            self.assertEqual(len(video), 4)                                   # three shots and the end card
            records = [p.info["recordFrame"] - 86400 for p in video]
            fps = recap.FPS
            self.assertEqual(records, [0, round(1.0 * fps), round(1.5 * fps), round(3.0 * fps)])   # cuts on plan
            self.assertEqual(video[0].info["startFrame"], 24)                 # 1s into a 24 fps clip
            self.assertEqual(video[0].lut[0], 1)                              # S-Log3 LUT on node 1
            self.assertIsNone(video[1].lut)                                   # not on clips that weren't log
            self.assertEqual(len(audio), 1)
            self.assertEqual(audio[0].info["recordFrame"], 86400)
            colors = {c for _, c, _ in fake.markers}
            self.assertEqual(colors, {"Red", "Blue", "Green"})                # drop, beats, crowd
            self.assertIn((round(1.0 * fps), "Red", "drop"), fake.markers)
            self.assertEqual((fake.settings["timelineResolutionWidth"], fake.settings["timelineResolutionHeight"]),
                             ("1080", "1920"))
            self.assertTrue((d / "slog3_to_rec709.cube").exists())
