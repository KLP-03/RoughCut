"""The edit list: one row per graphic, edited by a person in any spreadsheet app before anything renders.

Times are timeline timecodes (HH:MM:SS:FF, timeline starts at 01:00:00:00). Lists use " | " between items.
In list items, "Label :: text" shows a small label above the text (used by recap cards).
"""
import csv
from pathlib import Path

COLUMNS = ["id", "include", "start", "end", "type", "kicker", "text", "subtext", "items", "reveals",
           "side", "note_hold", "slide", "role", "reason", "notes", "options"]

# graphic types and the Resolve track they go on (V1 is the multicam edit)
TYPES = {
    "lower_third": 2, "callout": 2, "list_side": 2, "chip": 2,
    "statement": 3, "bullets": 3, "preview": 3, "recap": 3, "assignment": 3,
    "section_break": 3, "slide_content": 3, "snake": 3,
    "panel": 2, "lower_icon": 2, "snake_bar": 2,   # panel = opaque half screen; Resolve shifts her video right under it
    "placeholder": 4,
    "emphasis": 0,          # timeline marker only: James places a Motion Text Pro animation by hand
}
FULLSCREEN = {"snake", "statement", "bullets", "preview", "recap", "assignment", "section_break", "slide_content", "placeholder"}


def options(r: dict) -> dict:
    """The options column: "key=value; key=value" (e.g. "start=8; nums=off; icon=map-pin; shift=right")."""
    out = {}
    for part in (r.get("options") or "").split(";"):
        k, _, v = part.partition("=")
        if k.strip():
            out[k.strip().lower()] = v.strip()
    return out


def split_items(s: str) -> list[str]:
    return [x.strip() for x in (s or "").split("|") if x.strip()]


def read(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        r = {k: (r.get(k) or "").strip() for k in COLUMNS}
        if not r["id"]:
            continue
        r["include"] = r["include"].lower() not in ("no", "n", "false", "0", "skip")
        out.append(r)
    return out


def write(path, rows: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            if isinstance(r.get("include"), bool):
                r["include"] = "yes" if r["include"] else "no"
            w.writerow(r)
