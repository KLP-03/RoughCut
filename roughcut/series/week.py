"""Build a whole week of a series in one go: plan, render and Resolve script for every day.

    python -m roughcut.series.week PROJECT_DIR --clips CLIPS_DIR [--days 1,2,3]

PROJECT_DIR holds style/ (style json, LUT, fonts, fx) and plans/dayN_spans.json. Results go to
PROJECT_DIR/days/Day N/ and PROJECT_DIR/resolve_build_week.py. Already rendered pieces are reused,
so after changing one day's plan only what changed needs rendering again (delete a day's segments
folder to force it).
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

from . import build as B
from . import plan as PL
from .eyes import EyeFinder
from .resolve import build_week


def valid(p: Path) -> bool:
    if not p.exists():
        return False
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                       capture_output=True, text=True)
    return r.returncode == 0 and bool(r.stdout.strip())


def build_day(day: int, project: Path, clips: Path, words: dict, st: dict, style: Path) -> Path:
    t0 = time.time()
    spec = json.loads((project / f"plans/day{day}_spans.json").read_text())
    energy = {c: PL.load_energy(clips, c, project / "transcripts") for c in {sp[0] for sp in spec["spans"]}}
    plan = PL.make_plan(spec, words, st, energy, EyeFinder(clips, project / "transcripts"))
    out = project / f"days/Day {day}"
    (out / "segments").mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    asm = B.assemble(plan, words, st)
    lut = style.parent / st["grade"]["lut"]
    fonts = {k: str(style.parent / v) for k, v in st["fonts"].items()}
    old = json.loads((out / "_rows.json").read_text()) if (out / "_rows.json").exists() else []
    look = json.dumps([st["grade"], st["camera"], st["scripture"], st["transitions"]["open"]], sort_keys=True)
    for r in asm["rows"]:
        r["look"] = look      # a style change re-renders the pieces it affects
    segs = []
    for i, row in enumerate(asm["rows"]):
        dest = out / "segments" / f"seg_{i:03d}.mov"
        same = i < len(old) and {k: old[i].get(k) for k in ("clip", "in", "out", "cam", "move", "section", "look", "eye")} == \
            {k: row.get(k) for k in ("clip", "in", "out", "cam", "move", "section", "look", "eye")}
        if not (same and valid(dest)):
            B.render_segment(row, i, clips, st, lut, out / "segments", opener=(i == 0))
        segs.append(dest)
        print(f"  Day {day}: piece {i + 1}/{len(asm['rows'])}", end="\r", flush=True)
    (out / "_rows.json").write_text(json.dumps(asm["rows"]))
    tracks = B.render_tracks(asm, plan, st, fonts, out)
    elements = B.export_elements(asm, plan, st, fonts, out)
    name = f"JV Day {day}"
    final = B.finish(asm, segs, tracks, st, style.parent / "fx", out / f"{name}.mp4", out)
    for tmp in ("_base.mov", "_graphics.mov", "_captions.mov"):   # scratch files from finish(); the T7 is nearly full
        try:
            (out / tmp).unlink()
        except OSError:
            pass
    (out / "timeline.json").write_text(json.dumps({
        "name": name, "fps": float(B.FPS), "marks": asm["marks"], "rows": asm["rows"], "tracks": tracks,
        "elements": elements["elements"], "srt": elements["srt"],
        "lut": str(lut.resolve()), "segments": [str(p.resolve()) for p in segs], "clips": str(clips.resolve()),
        "fx": str((style.parent / "fx").resolve()), "style": st}, indent=1))
    print(f"  Day {day}: done in {(time.time() - t0) / 60:.1f} min, {asm['marks']['total'] / float(B.FPS):.0f}s long -> {final.name}")
    return final


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--clips", required=True)
    ap.add_argument("--days", default="1,2,3,4,5,6,7")
    a = ap.parse_args(argv)
    project, clips = Path(a.project).expanduser(), Path(a.clips).expanduser()
    style = project / "style/jv_style.json"
    st = json.loads(style.read_text())
    words = PL.load_words(project / "transcripts")
    for d in [int(x) for x in a.days.split(",")]:
        build_day(d, project, clips, words, st, style)
    print("Resolve script:", build_week(project))


if __name__ == "__main__":
    main()
