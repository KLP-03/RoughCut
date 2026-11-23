"""Transcribe a folder of videos once, with word timings, into a Projects folder.

    python -m roughcut.graphics.transcribe_batch SOURCE_DIR PROJECT_DIR [--model small] [--terms FILE]

Writes PROJECT_DIR/<video name>/transcript.json. Videos that already have one are skipped, so it can be
stopped and started again. Source videos are only read.
"""
import argparse
import json
import time
from pathlib import Path

from ..transcribe import transcribe
from .safety import check_output

VIDEO = {".mov", ".mp4", ".m4v", ".mxf"}


def videos(src: Path) -> list[Path]:
    return sorted(p for p in src.iterdir() if p.suffix.lower() in VIDEO and not p.name.startswith("._"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("project")
    ap.add_argument("--model", default="small")
    ap.add_argument("--language", default="en")
    ap.add_argument("--terms", help="text file of names and terms to help spelling (one prompt line)")
    a = ap.parse_args(argv)
    src = Path(a.source).expanduser().resolve()
    out = check_output(Path(a.project), src)
    prompt = Path(a.terms).read_text().strip() if a.terms else None
    todo = videos(src)
    print(f"{len(todo)} videos in {src}")
    for i, v in enumerate(todo, 1):
        dest = out / v.stem / "transcript.json"
        if dest.exists():
            print(f"[{i}/{len(todo)}] {v.name}: already transcribed, skipping")
            continue
        print(f"[{i}/{len(todo)}] {v.name}")
        t0 = time.time()
        segs = transcribe(str(v), a.model, a.language, words=True, initial_prompt=prompt)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.part")
        tmp.write_text(json.dumps({"source": str(v), "model": a.model, "segments": segs}, indent=1))
        tmp.replace(dest)
        print(f"  done in {(time.time() - t0) / 60:.1f} min, {len(segs)} segments")
    print("All transcripts are in", out)


if __name__ == "__main__":
    main()
