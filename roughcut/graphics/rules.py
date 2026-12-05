"""Check an edit list against the profile's planning rules before anything renders."""
import re

from .editlist import FULLSCREEN, TYPES, split_items
from .timecode import tc_to_sec

EVERGREEN = [
    (r"\b(19|20)\d\d\b", "a year"), (r"\btoday\b|\btonight\b", "'today'"),
    (r"\bthis (week|month|year)\b|\b(last|next) (week|month|year)\b", "a relative date"),
    (r"\brecent(ly)?\b|\bright now\b", "'recently/right now'"), (r"\$\s?\d", "a price"),
    (r"https?://|www\.|\.com\b", "a link"), (r"(^|\s)@\w", "a social handle"),
]


def words(r: dict) -> int:
    text = " ".join([r["kicker"], r["text"], r["subtext"]] + split_items(r["items"]))
    return len(text.split())


def check(rows: list[dict], profile: dict, duration: float | None = None) -> list[tuple]:
    plan = profile.get("plan", {})
    min_gap = plan.get("min_gap", 20)
    max_full = plan.get("max_fullscreen_share", 0.15)
    rt = plan.get("reading_time", {"per_word": 0.3, "base": 1.5})
    out = []
    live = []
    for r in rows:
        if not r["include"]:
            continue
        if r["type"] not in TYPES:
            out.append(("error", r["id"], f"unknown type {r['type']!r}"))
            continue
        try:
            s = tc_to_sec(r["start"])
            e = tc_to_sec(r["end"]) if r["end"] else s
        except Exception:
            out.append(("error", r["id"], f"bad timecode start={r['start']!r} end={r['end']!r}"))
            continue
        if r["type"] != "emphasis" and e <= s:
            out.append(("error", r["id"], "end is not after start"))
            continue
        live.append((s, e, r))
        if r["type"] not in ("emphasis", "placeholder", "section_break"):
            need = rt.get("base", 1.5) + rt.get("per_word", 0.3) * words(r)
            if e - s < need:
                out.append(("warn", r["id"], f"on screen {e - s:.1f}s, needs about {need:.1f}s to read"))
        items_vis = re.sub(r"\s@[\w:-]+", "", r["items"])   # "Label @icon" names are not shown on screen
        vis = " ".join([r["kicker"], r["text"], r["subtext"], items_vis])
        if plan.get("evergreen", True) and r["type"] != "placeholder":
            for pat, what in EVERGREEN:
                if re.search(pat, vis, re.I):
                    out.append(("warn", r["id"], f"not evergreen: contains {what}"))
        for t in split_items(r["reveals"]):
            if not (s <= tc_to_sec(t) <= e):
                out.append(("error", r["id"], f"reveal {t} is outside the graphic's time"))
    live.sort(key=lambda x: x[0])
    shown = [x for x in live if x[2]["type"] not in ("emphasis",)]
    prev = None
    for s, e, r in shown:
        if r["type"] == "placeholder":
            continue
        if prev is not None:
            ps, pe, pr = prev
            same_track = TYPES[pr["type"]] == TYPES[r["type"]]
            if s < pe and same_track:
                out.append(("error", r["id"], f"overlaps {pr['id']} on the same track"))
            # exempt: two items of one planned series, jump-cut covers, anything next to a section break
            exempt = (r["role"].lower() == pr["role"].lower() == "series" or "jump" in r["role"].lower()
                      or "section_break" in (r["type"], pr["type"]))
            if s >= pe and s - pe < min_gap and not exempt:
                out.append(("warn", r["id"], f"only {s - pe:.0f}s after {pr['id']} (min {min_gap}s)"))
        prev = (s, e, r)
    for s, e, r in live:
        if r["type"] != "placeholder":
            continue
        for s2, e2, r2 in live:
            if r2 is r or r2["type"] == "emphasis":
                continue
            if s2 < e + 3 and e2 > s - 3:
                out.append(("warn", r2["id"], f"within 3s of placeholder {r['id']} (keep clear in case the clip is cut)"))
    if duration:
        full = sum(e - s for s, e, r in live if r["type"] in FULLSCREEN and r["type"] != "placeholder")
        share = full / duration
        if share > max_full:
            out.append(("warn", "-", f"full-screen graphics cover {share:.0%} of the part (target under {max_full:.0%})"))
        n = len([x for x in shown if x[2]["type"] != "placeholder"])
        if n:
            out.append(("info", "-", f"{n} graphics, about one every {duration / n / 60:.1f} min; full-screen {share:.0%}"))
    return out


def report(results) -> str:
    if not results:
        return "No issues."
    order = {"error": 0, "warn": 1, "info": 2}
    return "\n".join(f"{lvl.upper():5s} {rid:6s} {msg}" for lvl, rid, msg in sorted(results, key=lambda x: order[x[0]]))
