"""roughcut graphics mode.

    python -m roughcut.graphics check   PART_DIR --profile PROFILE
    python -m roughcut.graphics render  PART_DIR --profile PROFILE [--only ID,ID]
    python -m roughcut.graphics resolve PART_DIR [--timeline NAME]
    python -m roughcut.graphics review  PART_DIR --video FIRST_CUT
    python -m roughcut.graphics jumpcuts PART_DIR --video FIRST_CUT
    python -m roughcut.graphics all     PART_DIR --profile PROFILE --video FIRST_CUT

PART_DIR holds editlist.csv (and transcript.json). Everything is written to PART_DIR/graphics.
The timeline name defaults to the folder name (e.g. "Mod 1 Part 1").
"""
import argparse
import subprocess
from pathlib import Path

from . import editlist, rules
from .profile import load_profile
from .render import render_rows
from .resolve_graphics import write_script
from .review import review_mp4
from .safety import check_output
from . import jumpcuts
from .editlist import FULLSCREEN
from .timecode import sec_to_frame, sec_to_tc, tc_to_sec
import json


def duration_of(video: Path) -> float | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True, check=True).stdout
        return float(out.strip())
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "render", "resolve", "review", "jumpcuts", "all"])
    ap.add_argument("part")
    ap.add_argument("--profile")
    ap.add_argument("--video", help="the part's first-cut file (read only), for the review MP4 and length")
    ap.add_argument("--timeline", help="Resolve timeline name (default: the part folder's name)")
    ap.add_argument("--only", help="comma-separated row ids to render")
    ap.add_argument("--mov", action="store_true", help="render ProRes .mov files (old format) instead of PNG sequences")
    ap.add_argument("--shift-video", action="store_true", help="build the stepped V2 copies that slide her video under half screens (off: just mark them)")
    a = ap.parse_args(argv)

    part = Path(a.part).expanduser().resolve()
    sources = [Path(a.video).expanduser().resolve().parent] if a.video else []
    out = check_output(part / "graphics", *sources)
    rows = editlist.read(part / "editlist.csv")
    timeline = a.timeline or part.name

    if a.command == "jumpcuts":
        if not a.video:
            raise SystemExit("--video is required to find jump cuts")
        cuts = jumpcuts.detect(Path(a.video))
        jumpcuts.save(cuts, out / "jumpcuts.json")
        print(f"{sum(c['kind'] == 'jump' for c in cuts)} jump cuts, {sum(c['kind'] == 'angle' for c in cuts)} camera switches")
        for c in cuts:
            if c["kind"] == "jump":
                print("  jump cut at", sec_to_tc(c["time"]), f"(change {c['change']})")
        return
    if a.command in ("check", "render", "all"):
        if not a.profile:
            raise SystemExit("--profile is required for check and render")
        p = load_profile(a.profile)
        res = rules.check(rows, p, duration_of(Path(a.video)) if a.video else None)
        print(rules.report(res))
        if any(x[0] == "error" for x in res):
            raise SystemExit("Fix the errors above in editlist.csv, then run again.")
        if a.command == "check":
            return
        only = set(a.only.split(",")) if a.only else None
        render_rows(rows, p, out, only, mov=a.mov)
    if a.command in ("resolve", "all"):
        extra = []
        jc = out / "jumpcuts.json"
        if jc.exists():  # mark jump cuts that no full-screen graphic covers
            full = [(tc_to_sec(r["start"]), tc_to_sec(r["end"])) for r in rows
                    if r["include"] and r["type"] in FULLSCREEN and r["end"]]
            for c in json.loads(jc.read_text()):
                if c["kind"] == "jump" and not any(s0 + 0.5 <= c["time"] <= e0 - 0.5 for s0, e0 in full):
                    extra.append({"offset": sec_to_frame(c["time"]), "frames": 1, "color": "Red", "tc": sec_to_tc(c["time"]),
                                  "name": "Jump cut (uncovered)", "note": "Switch angle, punch in, or cover with a graphic"})
            print(f"{len(extra)} uncovered jump cuts will get red markers")
        script = write_script(rows, out / "renders", timeline, out / f"resolve_{timeline.replace(' ', '_')}.py", extra,
                              shift_video=a.shift_video)
        print("Resolve script:", script)
        print("In Resolve: Workspace > Console (Py3), then run:")
        print(f'  exec(open("{script}").read())')
    if a.command in ("review", "all"):
        if not a.video:
            raise SystemExit("--video is required for the review MP4")
        mp4 = review_mp4(rows, out / "renders", Path(a.video), out / f"{timeline} REVIEW.mp4")
        print("Review MP4:", mp4)


if __name__ == "__main__":
    main()
