"""Find where the speaker's eyes are, so every crop, punch-in and zoom can keep the eye line in the same place.

Positions are fractions of the upright source frame (0..1 across, 0..1 down). Results are cached per clip.
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

_CASCADES = {}
SW, SH = 540, 960      # analysis size for an upright 9:16 frame


def _cascade(name):
    if name not in _CASCADES:
        _CASCADES[name] = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return _CASCADES[name]


def _frame(src: Path, t: float) -> np.ndarray | None:
    """One grey frame at time t, upright (ffmpeg applies the camera's rotation flag)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src), "-frames:v", "1",
                          "-vf", f"scale={SW}:{SH}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    if len(raw) != SW * SH:
        return None
    return np.frombuffer(raw, np.uint8).reshape(SH, SW)


def detect(gray: np.ndarray):
    """Eye-line point of the largest face. alt2 finds his face reliably on this footage; default is the backup."""
    for name, mn in (("haarcascade_frontalface_alt2.xml", 3), ("haarcascade_frontalface_default.xml", 4)):
        faces = [f for f in _cascade(name).detectMultiScale(gray, 1.05, mn, minSize=(SW // 10, SW // 10))
                 if f[1] < SH * 0.7]
        if faces:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            return (round((x + w / 2) / SW, 4), round((y + 0.40 * h) / SH, 4))   # eyes ~40% down the face box
    return None


class EyeFinder:
    def __init__(self, clips: Path, cache_dir: Path):
        self.clips, self.cache_dir = Path(clips), Path(cache_dir)
        self.cache = {}

    def _load(self, clip):
        if clip not in self.cache:
            p = self.cache_dir / clip / "eyes.json"
            self.cache[clip] = json.loads(p.read_text()) if p.exists() else {}
        return self.cache[clip]

    def _save(self, clip):
        p = self.cache_dir / clip / "eyes.json"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self.cache[clip]))
        except OSError:
            pass

    def at(self, clip: str, t: float):
        c = self._load(clip)
        key = f"{t:.1f}"
        if key not in c:
            src = next(self.clips.glob(f"{clip}.*"))
            g = _frame(src, t)
            c[key] = detect(g) if g is not None else None
            self._save(clip)
        return c[key]

    def for_span(self, clip: str, a: float, b: float, fallback=(0.5, 0.3)):
        """Median eye position over a piece (three samples), so a gesture or blink doesn't throw it off."""
        ts = [a + 0.3, (a + b) / 2, b - 0.3] if b - a > 0.8 else [(a + b) / 2]
        pts = [p for p in (self.at(clip, t) for t in ts) if p]
        if not pts:
            return list(fallback)
        return [round(float(np.median([p[0] for p in pts])), 4), round(float(np.median([p[1] for p in pts])), 4)]
