"""Turn hand-picked spans (the takes to keep) into a frame-ready edit plan.

A span is [clip, first_word_start, last_word_end, section]. This adds breathing room around each span without
reaching into neighbouring words, splits a span where the speaker paused too long, and assigns the camera:
the hook and CTA open wide, and the picture switches between wide and the punch-in at cuts, so jump cuts
are hidden the same way every day.

    python -m roughcut.series.plan SPANS.json --style STYLE.json --transcripts DIR --out PLAN.json
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

HOP = 0.01   # energy frames are 10 ms apart


def load_words(tdir: Path) -> dict:
    out = {}
    for p in sorted(Path(tdir).glob("*/transcript.json")):
        segs = json.loads(p.read_text())["segments"]
        out[p.parent.name] = [{"word": w.get("word", w.get("w", "")), "start": w["start"], "end": w["end"]}
                              for s in segs for w in s.get("words", [])]
    return out


def pad(clip_words, a, b, lead, tail):
    before = [w["end"] for w in clip_words if w["end"] <= a + 0.005]
    after = [w["start"] for w in clip_words if w["start"] >= b - 0.005]
    lo = max(a - lead, (max(before) + 0.02) if before else 0.0)
    hi = min(b + tail, (min(after) - 0.02) if after else b + tail)
    return round(lo, 3), round(max(hi, b), 3)


def load_energy(clips: Path, clip: str, cache_dir: Path) -> np.ndarray:
    """Loudness (RMS, 10 ms hop) of a clip's audio, cached next to its transcript."""
    cache = cache_dir / clip / "energy.npy"
    if cache.exists():
        return np.load(cache)
    src = next(Path(clips).glob(f"{clip}.*"))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    hop, win = 160, 320
    n = max(1, (len(x) - win) // hop)
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-12)
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        np.save(cache, rms)
    except OSError:
        pass
    return rms


def _quiet_level(rms: np.ndarray) -> float:
    return max(float(np.percentile(rms, 12)) * 2.2, 10 ** (-48 / 20))


def snap_in(rms, a, lower):
    """Start just before the speech actually begins: the quietest moment shortly before the first word."""
    lo = max(lower, a - 0.35)
    i0, i1 = int(lo / HOP), max(int((a + 0.06) / HOP), int(lo / HOP) + 1)
    seg = rms[i0:i1]
    if len(seg) == 0:
        return a
    thr = _quiet_level(rms)
    quiet = np.where(seg < thr)[0]
    t = (i0 + quiet[-1]) * HOP if len(quiet) else (i0 + int(np.argmin(seg))) * HOP
    return max(lower, t - 0.03)


def snap_out(rms, b, upper):
    """End once the last word has really finished: the first quiet stretch after it, plus a short tail."""
    hi = min(upper, b + 0.5)
    i0, i1 = int(max(b - 0.05, 0) / HOP), int(hi / HOP)
    seg = rms[i0:i1]
    if len(seg) == 0:
        return b
    thr = _quiet_level(rms)
    run = 0
    for j, v in enumerate(seg):
        run = run + 1 if v < thr else 0
        if run >= 6:                                   # 60 ms of quiet
            return min(upper, (i0 + j - 5) * HOP + 0.06)
    return min(upper, (i0 + int(np.argmin(seg))) * HOP + 0.02)


def split_pauses(clip_words, a, b, max_gap, keep, rms=None):
    """Cut out long silences inside a span, keeping `keep` seconds of each pause."""
    ws = [w for w in clip_words if w["start"] >= a - 0.005 and w["end"] <= b + 0.005]
    parts, start = [], a
    for w0, w1 in zip(ws, ws[1:]):
        if w1["start"] - w0["end"] > max_gap:
            if rms is not None:
                end = snap_out(rms, w0["end"], w1["start"])
                nxt = snap_in(rms, w1["start"], end)
                if nxt - end < 0.2:          # the "pause" was really speech; leave it alone
                    continue
                parts.append((start, min(end + keep / 2, nxt)))
                start = max(nxt - keep / 2, parts[-1][1])
            else:
                parts.append((start, w0["end"] + keep / 2))
                start = w1["start"] - keep / 2
    parts.append((start, b))
    return parts


def make_plan(spec: dict, words: dict, st: dict, energy: dict | None = None, eyes=None) -> dict:
    """energy: optional {clip: rms array}. With it, cut points snap to the real silences in the audio
    instead of trusting the transcriber's word times, which can be a tenth of a second or more off."""
    e, cam = st["edit"], st["camera"]
    rows = []
    for clip, a, b, section in spec["spans"]:
        cw = words[clip]
        rms = (energy or {}).get(clip)
        if rms is not None:
            before = [w["end"] for w in cw if w["end"] <= a + 0.005]
            after = [w["start"] for w in cw if w["start"] >= b - 0.005]
            lower = (max(before) + 0.02) if before else 0.0
            upper = (min(after) - 0.02) if after else b + 0.6
            lo, hi = snap_in(rms, a, lower), snap_out(rms, b, upper)
            lo, hi = round(max(lower, lo - e["lead_in"] / 2), 3), round(min(upper, hi + e["tail"] / 2), 3)
        else:
            lo, hi = pad(cw, a, b, e["lead_in"], e["tail"])
        pieces = [(lo, hi)] if section == "scripture" else split_pauses(cw, lo, hi, e.get("max_gap", 0.6), e["pause_keep"], rms)
        for p0, p1 in pieces:
            rows.append({"clip": clip, "in": round(p0, 3), "out": round(p1, 3), "section": section})
    # Neighbouring pieces from the same clip must not overlap (that would repeat a breath or a syllable).
    for r0, r1 in zip(rows, rows[1:]):
        if r0["clip"] == r1["clip"] and r0["in"] < r1["in"] < r0["out"]:
            mid = round((r1["in"] + r0["out"]) / 2, 3)
            r0["out"], r1["in"] = mid, mid
    # Long pieces are split at their biggest pause near the middle, so the camera can change there too.
    split = []
    for r in rows:
        if r["section"] != "scripture" and r["out"] - r["in"] > cam["max_shot"]:
            ws = [w for w in words[r["clip"]] if r["in"] <= w["start"] and w["end"] <= r["out"]]
            mid = (r["in"] + r["out"]) / 2
            gaps = [((w1["start"] - w0["end"]) - abs((w0["end"] + w1["start"]) / 2 - mid) * 0.08, (w0["end"] + w1["start"]) / 2)
                    for w0, w1 in zip(ws, ws[1:]) if cam["min_shot"] < (w0["end"] - r["in"]) and (r["out"] - w1["start"]) > cam["min_shot"]]
            if gaps:
                t = round(max(gaps)[1], 3)
                split += [dict(r, out=t), dict(r, **{"in": t})]
                continue
        split.append(r)
    rows = split
    # Cameras: each section after the scripture (and the hook) opens wide; every cut inside a section switches
    # between wide and the punch-in, which hides the jump.
    current, prev_section = "wide", None
    for r in rows:
        if r["section"] == "scripture":
            r["cam"] = "blur"
        elif prev_section in (None, "scripture"):
            current = "wide"
            r["cam"] = current
        else:
            current = "tight" if current == "wide" else "wide"
            r["cam"] = current
        prev_section = r["section"]
    # Movement, same rules every day: slow push on long wide shots, quick punch on marked emphasis words.
    mv = st.get("moves", {})
    for r in rows:
        if r["section"] == "scripture":
            continue
        if r["cam"] == "wide" and r["out"] - r["in"] >= mv.get("drift_min", 4.0):
            r["move"] = {"type": "drift", "to": mv.get("drift_to", 1.06)}
    for clip, t in spec.get("emphasis", []):
        for r in rows:
            if r["clip"] == clip and r["in"] <= t < r["out"] and r["section"] != "scripture":
                r["move"] = {"type": "push", "at": round(t - r["in"] - 0.05, 3), "to": mv.get("push_to", 1.14),
                             "frames": mv.get("push_frames", 5)}
    # Eye line: every crop and zoom is anchored on where his eyes are, so they stay put on screen through
    # punch-ins, push-ins and cuts.
    for r in rows:
        r["eye"] = eyes.for_span(r["clip"], r["in"], r["out"]) if eyes is not None else [0.5, 0.3]
    out = {k: v for k, v in spec.items() if k != "spans"}
    out["segments"] = rows
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spans")
    ap.add_argument("--style", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spans).read_text())
    st = json.loads(Path(a.style).read_text())
    plan = make_plan(spec, load_words(Path(a.transcripts)), st)
    Path(a.out).write_text(json.dumps(plan, indent=1))
    total = sum(r["out"] - r["in"] for r in plan["segments"])
    print(f"Day {plan['day']}: {len(plan['segments'])} pieces, {total:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
