"""Timecode helpers for 23.976 fps timelines that start at 01:00:00:00 (non-drop, 24 frames per timecode second)."""
from fractions import Fraction

FPS = Fraction(24000, 1001)
TC_BASE = 24
START_TC = "01:00:00:00"


def tc_to_frames(tc: str) -> int:
    h, m, s, f = (int(x) for x in tc.replace(";", ":").split(":"))
    return ((h * 60 + m) * 60 + s) * TC_BASE + f


def frames_to_tc(frames: int) -> str:
    f = frames % TC_BASE
    s = frames // TC_BASE
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{f:02d}"


START = tc_to_frames(START_TC)


def sec_to_frame(sec: float) -> int:
    """Seconds into the video -> frame number from the start of the video."""
    return round(Fraction(sec).limit_denominator(100000) * FPS)


def frame_to_sec(frame: int) -> float:
    return float(frame / FPS)


def sec_to_tc(sec: float, start: int = START) -> str:
    """Seconds into the video -> timeline timecode (start of timeline = 01:00:00:00)."""
    return frames_to_tc(start + sec_to_frame(sec))


def tc_to_sec(tc: str, start: int = START) -> float:
    return frame_to_sec(tc_to_frames(tc) - start)
