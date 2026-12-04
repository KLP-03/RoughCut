import json
import tempfile
import unittest
from pathlib import Path

from roughcut.graphics.safety import check_output
from roughcut.graphics.transcribe_batch import videos
from roughcut.transcribe import load_transcript


class SafetyTests(unittest.TestCase):
    def test_refuses_outside_projects(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                check_output(Path(d) / "Trimm" / "out")

    def test_refuses_inside_source(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "Projects" / "footage"
            with self.assertRaises(SystemExit):
                check_output(src / "out", src)

    def test_allows_projects(self):
        with tempfile.TemporaryDirectory() as d:
            ok = check_output(Path(d) / "Projects" / "SOAR", Path(d) / "Trimm")
            self.assertEqual(ok.name, "SOAR")


class TranscriptTests(unittest.TestCase):
    def test_words_survive_loading(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.json"
            p.write_text(json.dumps({"segments": [
                {"start": 1, "end": 2, "text": " Hi there ", "words": [{"w": "Hi", "start": 1.0, "end": 1.3}]},
                {"start": 2, "end": 3, "text": "No words"}]}))
            segs = load_transcript(str(p))
            self.assertEqual(segs[0]["words"][0]["w"], "Hi")
            self.assertNotIn("words", segs[1])
            self.assertEqual(segs[0]["text"], "Hi there")

    def test_video_listing_skips_mac_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("Mod 1.mov", "._Mod 1.mov", "notes.txt", "Mod 2.MP4"):
                (Path(d) / n).write_text("x")
            self.assertEqual([p.name for p in videos(Path(d))], ["Mod 1.mov", "Mod 2.MP4"])


class TimecodeTests(unittest.TestCase):
    def test_round_trip(self):
        from roughcut.graphics.timecode import sec_to_tc, tc_to_sec, tc_to_frames, frames_to_tc
        self.assertEqual(sec_to_tc(0), "01:00:00:00")
        self.assertEqual(frames_to_tc(tc_to_frames("01:03:16:05")), "01:03:16:05")
        self.assertAlmostEqual(tc_to_sec("01:00:24:00"), 24.024, places=3)  # 576 frames at 23.976 = 24.024 s

    def test_sec_to_tc_counts_frames(self):
        from roughcut.graphics.timecode import sec_to_tc
        self.assertEqual(sec_to_tc(1001 / 24000 * 25), "01:00:01:01")


def _row(**k):
    from roughcut.graphics.editlist import COLUMNS
    return {**{c: "" for c in COLUMNS}, "include": True, **k}


def _profile():
    return {"plan": {"min_gap": 20, "max_fullscreen_share": 0.15, "reading_time": {"per_word": 0.3, "base": 1.5},
                     "evergreen": True}}


class EditListTests(unittest.TestCase):
    def test_round_trip_keeps_include_and_items(self):
        from roughcut.graphics import editlist
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.csv"
            editlist.write(p, [_row(id="g1", type="bullets", start="01:00:01:00", end="01:00:09:00",
                                    items="One | Two", include=False)])
            r = editlist.read(p)[0]
            self.assertFalse(r["include"])
            self.assertEqual(editlist.split_items(r["items"]), ["One", "Two"])


class RuleTests(unittest.TestCase):
    def test_overlap_on_same_track_is_an_error(self):
        from roughcut.graphics.rules import check
        rows = [_row(id="a", type="callout", start="01:00:10:00", end="01:00:20:00", text="One two"),
                _row(id="b", type="callout", start="01:00:15:00", end="01:00:25:00", text="Three")]
        self.assertIn("error", [x[0] for x in check(rows, _profile())])

    def test_flags_dates_and_short_reading_time(self):
        from roughcut.graphics.rules import check
        rows = [_row(id="a", type="statement", start="01:00:10:00", end="01:00:11:00",
                     text="Join us this week for the 2027 summit and many more words to read")]
        msgs = " ".join(x[2] for x in check(rows, _profile()))
        self.assertIn("not evergreen", msgs)
        self.assertIn("needs about", msgs)

    def test_placeholder_needs_clearance(self):
        from roughcut.graphics.rules import check
        rows = [_row(id="p", type="placeholder", start="01:00:10:00", end="01:00:14:00", text="Clip 1997"),
                _row(id="c", type="callout", start="01:00:15:00", end="01:00:22:00", text="Hi")]
        res = check(rows, _profile())
        self.assertTrue(any(x[1] == "c" and "placeholder" in x[2] for x in res))
        self.assertFalse(any(x[1] == "p" and "evergreen" in x[2] for x in res))


class TemplateTests(unittest.TestCase):
    def test_every_type_builds_a_complete_page(self):
        from roughcut.graphics.render import TEMPLATE_FOR, page_for
        p = {"_dir": Path("."), "video": {"width": 1920, "height": 1080, "fps": "24000/1001"},
             "fonts": {"heading": "Playfair Display", "body": "Montserrat", "files": []},
             "colors": {"text": "#FFF", "accent": "#D946EF", "accent_2": "#22D3EE", "scrim": "#000",
                        "rule": ["#22D3EE", "#6D28D9", "#FF4FD8"], "section_bg": ["#6366F1", "#000000"]},
             "layout": {}, "type": {"callout_size": 64, "lower_name_size": 54, "lower_title_size": 20,
                                    "bullet_heading_size": 54, "bullet_size": 44, "statement_size": 72,
                                    "section_title_size": 100}, "scrims": {}, "animation": {}}
        for kind in TEMPLATE_FOR:
            row = _row(id="x", type=kind, start="01:00:00:00", end="01:00:06:00", kicker="K", text="Title <b>",
                       subtext="Sub", items="A :: one | B | C" if kind != "section_break" else "1/4",
                       reveals="01:00:01:00 | 01:00:02:00")
            page, _ = page_for(row, p)
            self.assertNotIn("{{", page, kind)
            self.assertIn("&lt;b&gt;", page, kind)  # user text is escaped
            self.assertIn('window.__timelines["main"]', page)


class ResolveScriptTests(unittest.TestCase):
    def test_script_places_on_tracks_and_marks_emphasis(self):
        import json, re
        from roughcut.graphics.resolve_graphics import write_script
        with tempfile.TemporaryDirectory() as d:
            ren = Path(d) / "renders"
            ren.mkdir()
            (ren / "g1_callout").mkdir()
            for i in range(1, 4):
                (ren / "g1_callout" / f"frame_{i:06d}.png").write_bytes(b"x")
            rows = [_row(id="g1", type="callout", start="01:00:10:00", end="01:00:16:00", text="Hi"),
                    _row(id="g2", type="emphasis", start="01:00:20:00", end="01:00:22:00", text="Wow")]
            out = write_script(rows, ren, "Mod 1 Part 1", Path(d) / "r.py")
            src = out.read_text()
            compile(src, "r.py", "exec")
            plan = json.loads(re.search(r'PLAN = json.loads\(r"""(.*?)"""\)', src, re.S).group(1))
            self.assertEqual(plan["clips"][0]["track"], 2)
            self.assertEqual(plan["clips"][0]["offset"], 240)
            self.assertTrue(plan["clips"][0]["path"].endswith("frame_%06d.png"))
            self.assertEqual((plan["clips"][0]["first"], plan["clips"][0]["last"]), (1, 3))
            self.assertEqual(plan["markers"][0]["color"], "Purple")
            self.assertIn("DuplicateTimeline", src)


if __name__ == "__main__":
    unittest.main()
