"""Loudness of the audio, 10 ms at a time, and what it says about silences and unworded sounds."""
import subprocess

import numpy as np

HOP = 0.01


def energy(path: str) -> np.ndarray:
    """RMS loudness of the first audio track, one value per 10 ms."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1",
                          "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    hop, win = 160, 320
    n = max(1, (len(x) - win) // hop)
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    return np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-12)


def quiet_level(rms: np.ndarray) -> float:
    """Loudness below which a frame counts as silence (same rule series mode uses to snap cuts)."""
    return max(float(np.percentile(rms, 12)) * 2.2, 10 ** (-48 / 20))


def _runs(mask: np.ndarray):
    """(start, end) frame indexes of each run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def silent_mask(rms: np.ndarray, breath_max: float = 0.3) -> np.ndarray:
    """True where it is quiet. Short soft sounds (breaths, lip noise) count as quiet so pauses aren't
    split by them; anything as loud as speech does not."""
    thr = quiet_level(rms)
    loud = rms >= thr
    db = 20 * np.log10(rms + 1e-12)
    speech = float(np.median(db[loud])) if loud.any() else -20.0
    quiet = ~loud
    for a, b in _runs(loud):
        if (b - a) * HOP < breath_max and db[a:b].mean() < speech - 9:
            quiet[a:b] = True
    return quiet


def silences(rms: np.ndarray, lo: float, hi: float, min_len: float) -> list[tuple[float, float]]:
    """Quiet stretches of at least min_len seconds between lo and hi."""
    i0, i1 = max(0, int(lo / HOP)), min(len(rms), int(hi / HOP))
    if i1 <= i0:
        return []
    q = silent_mask(rms)[i0:i1]
    return [((i0 + a) * HOP, (i0 + b) * HOP) for a, b in _runs(q) if (b - a) * HOP >= min_len]


def unworded_sounds(rms: np.ndarray, words: list[dict], min_len: float = 0.28, clearance: float = 0.08):
    """Stretches loud enough to be voice where the transcript has no word: usually an 'uh' the transcriber
    dropped, a cough or a throat clear. Sounds touching a word are skipped, since they are more likely the
    end or start of that word than a separate sound."""
    loud = ~silent_mask(rms)
    covered = np.zeros(len(rms), bool)
    for w in words:
        covered[max(0, int((w["start"] - clearance) / HOP)):int((w["end"] + clearance) / HOP) + 1] = True
    out = []
    for a, b in _runs(loud & ~covered):
        if (b - a) * HOP >= min_len:
            out.append((round(a * HOP, 3), round(b * HOP, 3)))
    return out


def quiet_run(rms: np.ndarray, t: float, forward: bool = True, limit: float = 2.0) -> float:
    """How long it stays quiet going forward (or back) from time t."""
    q = silent_mask(rms)
    i, n, step = int(round(t / HOP)), 0, (1 if forward else -1)
    if not forward:
        i -= 1
    while 0 <= i < len(q) and q[i] and n * HOP < limit:
        n += 1
        i += step
    return n * HOP
