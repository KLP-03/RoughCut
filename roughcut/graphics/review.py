"""Burn the rendered graphics over the first cut into a review MP4 (for approval only, never the edit)."""
import subprocess
from pathlib import Path

from .render import TEMPLATE_FOR, seq_dir, seq_info
from .timecode import tc_to_sec


def review_mp4(rows: list[dict], renders_dir: Path, video: Path, out: Path, crf: int = 22, fps: str = "24000/1001") -> Path:
    clips = [(tc_to_sec(r["start"]), seq_info(seq_dir(renders_dir, r)))
             for r in rows if r["include"] and r["type"] in TEMPLATE_FOR]
    clips = [(t, s) for t, s in clips if s]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video)]
    for t, (pat, first, _, _) in clips:
        cmd += ["-itsoffset", f"{t:.3f}", "-framerate", fps, "-start_number", str(first), "-i", pat]
    chain, last = [], "[0:v]"
    for i in range(len(clips)):
        nxt = f"[v{i}]"
        chain.append(f"{last}[{i + 1}:v]overlay=eof_action=pass:format=auto{nxt}")
        last = nxt
    chain.append(f"{last}format=yuv420p[vout]")
    cmd += ["-filter_complex", ";".join(chain), "-map", "[vout]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(out)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    print(f"Burning {len(clips)} graphics into {out} ...")
    subprocess.run(cmd, check=True)
    return Path(out)
