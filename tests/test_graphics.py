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


if __name__ == "__main__":
    unittest.main()
