"""Score a clean-mode run against an answer key of planted and known moments in a test recording.

The key lists tests as {"id", "label", "expect", "at" + "n" | "span"}: "at" is the start of the first word in the
transcript and "n" how many words; "span" is [start, end] in seconds. expect is cut, keep, marker, shorten,
cut_or_marker or not_performed.
"""
from .audio import HOP, silences, silent_mask


def resolve(test: dict, words: list[dict]):
    if "span" in test:
        return tuple(test["span"])
    if "at" not in test:
        return None
    k = min(range(len(words)), key=lambda i: abs(words[i]["start"] - test["at"]))
    if abs(words[k]["start"] - test["at"]) > 0.05:
        return None
    ws = words[k:k + test.get("n", 1)]
    return ws[0]["start"], ws[-1]["end"]


def _covered(cuts, a, b, loud=None):
    """Share of the moment that was removed. With a loudness mask, only the sound in it counts, so closing
    up a silence inside a kept sentence isn't mistaken for cutting the sentence."""
    if loud is not None:
        i0, i1 = int(a / HOP), max(int(b / HOP), int(a / HOP) + 1)
        frames = [i for i in range(i0, min(i1, len(loud))) if loud[i]]
        if frames:
            gone = sum(1 for i in frames if any(c["start"] <= i * HOP < c["end"] for c in cuts))
            return gone / len(frames)
    return sum(max(0.0, min(b, c["end"]) - max(a, c["start"])) for c in cuts) / max(b - a, 1e-6)


def check(test, words, result, rms, keep_gap) -> tuple[str, str]:
    exp = test["expect"]
    if exp == "not_performed":
        return "skip", "not performed in this take"
    span = resolve(test, words)
    if span is None:
        return "error", "couldn't find this moment in the transcript"
    a, b = span
    cuts = result["cuts"]
    cov = _covered(cuts, a, b, None if exp == "shorten" else ~silent_mask(rms))
    marked = [m for m in result["markers"] if a - 0.3 <= m["time"] <= b + 0.3]
    if exp == "cut":
        return ("pass" if cov >= 0.6 else "fail"), f"{cov:.0%} cut" + (f", marker: {marked[0]['kind']}" if marked else "")
    if exp == "keep":
        return ("pass" if cov <= 0.15 else "fail"), f"{cov:.0%} cut" + (f", marker: {marked[0]['kind']}" if marked else "")
    if exp == "marker":
        if marked:
            return "pass", f"marker: {marked[0]['kind']}"
        return "fail", f"no marker ({cov:.0%} cut)"
    if exp == "cut_or_marker":
        if cov >= 0.6 or marked:
            return "pass", f"{cov:.0%} cut" + (f", marker: {marked[0]['kind']}" if marked else "")
        return "fail", f"{cov:.0%} cut, no marker"
    if exp == "shorten":
        from .edl import _complement
        left = [s for k0, k1 in _complement(cuts, max(b, result['duration']))
                for s in silences(rms, max(a, k0), min(b, k1), keep_gap + 0.25)]
        return ("pass" if not left else "fail"), ("pause closed up" if not left else
                                                 f"{max(s[1] - s[0] for s in left):.1f}s pause left")
    return "error", f"unknown expectation {exp}"


def score(key: dict, words, result, rms, keep_gap) -> dict:
    rows = []
    for t in key["tests"]:
        status, detail = check(t, words, result, rms, keep_gap)
        rows.append({"id": t["id"], "label": t["label"], "expect": t["expect"], "status": status, "detail": detail})
    done = [r for r in rows if r["status"] in ("pass", "fail")]
    return {"rows": rows, "passed": sum(r["status"] == "pass" for r in done), "scored": len(done)}


def to_markdown(sc: dict, summary: dict) -> str:
    lines = [f"# Clean mode scorecard: {summary['source']}", "",
             f"**{sc['passed']} of {sc['scored']} passed.** Pace: {summary['pace']}. "
             f"{summary['cut_count']} cuts and {summary['shorten_count']} shortened pauses remove "
             f"{summary['removed']:.0f}s of {summary['duration']:.0f}s; {summary['marker_count']} markers left for review.", "",
             "| Test | What | Expected | Result | Detail |", "| --- | --- | --- | --- | --- |"]
    for r in sc["rows"]:
        mark = {"pass": "PASS", "fail": "**FAIL**", "skip": "skip", "error": "error"}[r["status"]]
        lines.append(f"| {r['id']} | {r['label']} | {r['expect']} | {mark} | {r['detail']} |")
    return "\n".join(lines) + "\n"
