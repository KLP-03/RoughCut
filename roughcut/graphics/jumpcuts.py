"""Find the cuts in a first-cut file and tell camera switches from jump cuts.

A camera switch changes the whole picture (different angle). A jump cut keeps the same angle, so the picture
barely changes except where she moved. We score each cut by how similar the frames on either side are.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

W, H = 96, 54


def _frames(video: Path, hwaccel: bool = True):
    """Yield (time, small grayscale frame) for every frame, decoded at low resolution."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if hwaccel:
        cmd += ["-hwaccel", "auto"]
    cmd += ["-i", str(video), "-an", "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"]
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                            "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout
    # some files report the rate more than once (extra lines, timecode tracks): take the first real value
    rate = next((x for x in probe.split() if x != "0/0"), "24000/1001")
    num, _, den = rate.partition("/")
    fps = float(num) / float(den or 1)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H
    i = 0
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield i / fps, np.frombuffer(buf, np.uint8).astype(np.float32)
        i += 1
    proc.wait()


def detect(video: Path, min_change: float = 6.0, angle: float = 28.0, hwaccel: bool = True) -> list[dict]:
    """Each cut: time, change (mean abs pixel difference 0-255 between the two frames), kind 'jump' or 'angle'.

    A cut is a one-frame spike: much bigger than the change just before and after it (normal movement is smooth).
    Measured on SOAR footage: movement 1-5, camera switches 37-47. Spikes under `angle` are jump cuts.
    """
    times, diffs, prev = [], [], None
    for t, f in _frames(video, hwaccel):
        if prev is not None:
            times.append(t)
            diffs.append(float(np.mean(np.abs(f - prev))))
        prev = f
    cuts = []
    for i, d in enumerate(diffs):
        around = [diffs[j] for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < len(diffs)]
        if d >= min_change and d > 3 * (max(around) if around else 0):
            cuts.append({"time": round(times[i], 3), "change": round(d, 1), "kind": "angle" if d >= angle else "jump"})
    return cuts


def save(cuts: list[dict], path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)   # the part's graphics folder may not exist yet on a first run
    Path(path).write_text(json.dumps(cuts, indent=1))
