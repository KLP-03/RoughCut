"""Generated effects for the series: sound effects (whoosh, camera shutter) and a film-burn light-leak transition.

Everything is synthesized with numpy, so no stock files or CapCut assets are needed. A fixed random seed
makes every run identical, which keeps all seven days of a week matching.
"""
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SR = 48000


def _write_wav(path: Path, x: np.ndarray) -> Path:
    path = Path(path)
    x = np.clip(x, -1, 1)
    stereo = np.stack([x, x], axis=1) if x.ndim == 1 else x
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((stereo * 32767).astype("<i2").tobytes())
    return path


def _bandpass_noise(n: int, lo: np.ndarray, hi: np.ndarray, rng) -> np.ndarray:
    """Noise whose band moves over time (crude STFT-domain filter, good enough for a whoosh)."""
    hop, win = 512, 2048
    noise = rng.standard_normal(n + win)
    out = np.zeros(n + win)
    window = np.hanning(win)
    freqs = np.fft.rfftfreq(win, 1 / SR)
    for i, start in enumerate(range(0, n, hop)):
        t = min(start, n - 1)
        spec = np.fft.rfft(noise[start:start + win] * window)
        c = (lo[t] * hi[t]) ** 0.5
        width = max(0.25, 0.5 * np.log(hi[t] / lo[t]))
        band = np.exp(-0.5 * ((np.log(freqs + 1) - np.log(c)) / width) ** 2)
        out[start:start + win] += np.fft.irfft(spec * band) * window
    return out[:n]


def whoosh(path: Path, dur=0.85, peak=0.33, seed=7) -> Path:
    """A swoosh of air that sweeps up in pitch, peaks at `peak` seconds (when the slide-in lands), then trails off,
    panning right to left with the picture."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    # band centre rises to the peak then falls (doppler), band gets wider near the peak
    rise = np.clip(t / peak, 0, 1)
    fall = np.clip((t - peak) / (dur - peak), 0, 1)
    centre = 250 + 3200 * rise ** 2 * (1 - 0.75 * fall)
    hi = centre * (2.2 + 1.5 * np.exp(-((t - peak) / 0.08) ** 2))
    air = _bandpass_noise(n, centre / 1.8, hi, rng)
    body = _bandpass_noise(n, np.full(n, 90.0), np.full(n, 400.0), rng) * 0.5
    env = np.where(t < peak, (t / peak) ** 2.5, np.exp(-(t - peak) / 0.16))
    x = (air + body) * env
    x /= np.abs(x).max() + 1e-9
    pan = np.clip((t - 0.05) / (peak + 0.15), 0, 1)          # starts right, settles centre-left
    left, right = x * (0.35 + 0.65 * pan), x * (1.0 - 0.45 * pan)
    return _write_wav(path, np.stack([left, right], axis=1) * 0.9)


def shutter(path: Path, seed=11) -> Path:
    """Two mechanical clicks about 70 ms apart, like a camera shutter."""
    rng = np.random.default_rng(seed)
    n = int(0.25 * SR)
    x = np.zeros(n)
    for at, amp, decay in ((0.0, 1.0, 900), (0.072, 0.75, 650)):
        k = int(at * SR)
        m = int(0.05 * SR)
        tt = np.arange(m) / SR
        burst = rng.standard_normal(m) * np.exp(-tt * decay)
        tone = np.sin(2 * np.pi * 2400 * tt) * np.exp(-tt * 1400) * 0.6
        x[k:k + m] += amp * (burst + tone)
    # small high-pass so it reads as a click, not a thump
    x = np.diff(np.concatenate([[0], x])) * 3 + x * 0.3
    x /= np.abs(x).max() + 1e-9
    return _write_wav(path, x * 0.7)


def film_burn_frames(n_frames: int, w=1080, h=1920, seed=3) -> list[Image.Image]:
    """Warm light leak that flares across the frame, peaks mid-transition, with a thin horizontal light streak.

    The cut underneath should sit on the peak frame (index n_frames // 2), which is the brightest.
    """
    rng = np.random.default_rng(seed)
    sw, sh = w // 6, h // 6                       # draw small, blur and scale up: soft and fast
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    palette = [np.array(c, np.float32) for c in ((255, 120, 40), (255, 60, 30), (255, 220, 170), (60, 170, 200))]
    blobs = [(rng.uniform(0, sw), rng.uniform(0, sh), rng.uniform(0.2, 0.42) * sw, palette[i % 4], rng.uniform(-1, 1))
             for i in range(6)]
    frames = []
    mid = (n_frames - 1) / 2
    for f in range(n_frames):
        p = 1 - abs(f - mid) / mid                 # 0 at the edges, 1 at the peak
        strength = p ** 1.6
        rgb = np.zeros((sh, sw, 3), np.float32)
        a = np.zeros((sh, sw), np.float32)
        for bx, by, r, col, drift in blobs:
            cx = bx + drift * sw * 0.5 * (f / max(n_frames - 1, 1) - 0.5) * 2
            g = np.exp(-(((xx - cx) ** 2 + (yy - by) ** 2) / (2 * r * r)))
            rgb += g[..., None] * col
            a += g
        col_avg = rgb / np.maximum(a[..., None], 1e-3)         # blended leak color at each pixel
        hot = (np.clip(a - 2.0, 0, 1) * 0.7)[..., None]                  # where blobs overlap, burn toward white-hot
        rgb = np.clip(col_avg * (1 - hot) + 255 * hot, 0, 255)
        a = np.clip(a * 1.3, 0, 1) * 0.93 * strength
        img = np.dstack([rgb, a * 255]).astype(np.uint8)
        im = Image.fromarray(img, "RGBA").resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(6))
        # light streak: a thin bright line that slides down across the frame
        streak_y = int(h * (0.25 + 0.5 * f / max(n_frames - 1, 1)))
        line = Image.new("RGBA", (w, 40), (0, 0, 0, 0))
        la = np.zeros((40, w), np.float32)
        la[17:23, :] = 1.0
        la *= np.clip(np.sin(np.linspace(0, np.pi, w)) * 1.3, 0, 1)
        lrgb = np.zeros((40, w, 3), np.uint8)
        lrgb[...] = (255, 200, 120)
        line = Image.fromarray(np.dstack([lrgb, (la * 255 * min(1, p * 2.5)).astype(np.uint8)]), "RGBA")
        line = line.filter(ImageFilter.GaussianBlur(3))
        im.alpha_composite(line, (0, max(0, min(h - 40, streak_y))))
        frames.append(im)
    return frames


def write_all(out_dir: Path, burn_frames: int = 14) -> dict:
    out = Path(out_dir)
    (out / "film_burn").mkdir(parents=True, exist_ok=True)
    paths = {"whoosh": whoosh(out / "whoosh.wav"), "shutter": shutter(out / "shutter.wav")}
    for i, im in enumerate(film_burn_frames(burn_frames)):
        im.save(out / "film_burn" / f"burn_{i:03d}.png", optimize=True)
    paths["film_burn"] = out / "film_burn"
    return paths


if __name__ == "__main__":
    import sys
    print(write_all(Path(sys.argv[1])))
