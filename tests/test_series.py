"""Tests for series mode: planning, captions and the S-Log3 LUT. No footage needed."""
import unittest

import numpy as np

from roughcut.series import build, lut, plan

STYLE = {
    "edit": {"pause_keep": 0.25, "lead_in": 0.08, "tail": 0.12, "max_gap": 0.6},
    "camera": {"wide_zoom": 1.0, "tight_zoom": 1.3, "tight_center_y": 0.33, "min_shot": 3.0, "max_shot": 9.0},
    "moves": {"drift_min": 4.0, "drift_to": 1.06, "push_to": 1.14, "push_frames": 5},
    "captions": {"max_words": 4, "max_chars": 24},
}


def w(word, s, e):
    return {"word": word, "start": s, "end": e}


class PlanTests(unittest.TestCase):
    def test_padding_never_reaches_into_neighbouring_words(self):
        words = [w("back.", 9.0, 9.95), w("After", 10.0, 10.4), w("you", 10.4, 10.6), w("Go", 10.65, 10.9)]
        lo, hi = plan.pad(words, 10.0, 10.6, 0.08, 0.12)
        self.assertGreaterEqual(lo, 9.95)
        self.assertLessEqual(hi, 10.65)

    def test_long_pause_is_split(self):
        words = [w("one", 0.0, 0.5), w("two", 2.0, 2.5)]
        parts = plan.split_pauses(words, 0.0, 2.5, 0.6, 0.25)
        self.assertEqual(len(parts), 2)

    def test_cuts_alternate_cameras_and_sections_open_wide(self):
        words = {"A": [w("x", t, t + 0.3) for t in np.arange(0, 60, 0.4)]}
        spec = {"day": 1, "spans": [["A", 0, 3, "hook"], ["A", 4, 10, "scripture"], ["A", 11, 14, "teaching"],
                                    ["A", 15, 18, "teaching"], ["A", 19, 22, "teaching"]]}
        rows = plan.make_plan(spec, words, STYLE)["segments"]
        cams = [r["cam"] for r in rows]
        self.assertEqual(cams[0], "wide")
        self.assertEqual(cams[1], "blur")
        self.assertEqual(cams[2:5], ["wide", "tight", "wide"])


class CaptionTests(unittest.TestCase):
    def test_groups_respect_word_limit_and_punctuation(self):
        words = [w("one", 0, .2), w("two", .2, .4), w("three.", .4, .6), w("four", .7, .9), w("five", .9, 1.1),
                 w("six", 1.1, 1.3), w("seven", 1.3, 1.5), w("eight", 1.5, 1.7)]
        groups = build.caption_groups(words, STYLE)
        self.assertEqual([len(g) for g in groups], [3, 4, 1])


class LutTests(unittest.TestCase):
    def test_mid_grey_and_monotonic(self):
        x = np.linspace(0, 1, 64)
        out = lut.transform(np.stack([x, x, x], 1))[:, 1]
        self.assertTrue(np.all(np.diff(out) >= -1e-6))
        grey = lut.transform(np.array([[420 / 1023] * 3]))[0, 1]   # S-Log3 code value for 18% grey
        self.assertAlmostEqual(grey, 0.18 ** (1 / 2.4), delta=0.05)


class EyeLineTests(unittest.TestCase):
    def test_punch_in_keeps_eyes_in_place(self):
        st = {"camera": {"wide_zoom": 1.0, "tight_zoom": 1.3}}
        ex, ey = 0.47, 0.30
        f = build.crop_filter("tight", st, (ex, ey))
        cw, ch, left, top = [int(v) for v in f.split(",")[0][5:].split(":")]
        # where the eye point lands inside the crop, as a fraction of the frame
        self.assertAlmostEqual((ex * 2160 - left) / cw, ex, delta=0.002)
        self.assertAlmostEqual((ey * 3840 - top) / ch, ey, delta=0.002)


if __name__ == "__main__":
    unittest.main()
