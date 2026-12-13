"""Turn word decisions into an edit: cut ranges, kept ranges and markers on the source timeline."""
from ..series.plan import snap_in, snap_out
from .audio import quiet_run, silences, unworded_sounds

PACE = {"teaching": 0.4, "social": 0.2}   # seconds of pause left wherever a cut or a long pause is closed up


def _merge(cuts: list[dict]) -> list[dict]:
    cuts = sorted((c for c in cuts if c["end"] - c["start"] > 0.01), key=lambda c: c["start"])
    out = []
    for c in cuts:
        if out and c["start"] <= out[-1]["end"] + 0.02:
            o = out[-1]
            o["end"] = max(o["end"], c["end"])
            if c["action"] == "cut":
                o["action"] = "cut"
            for key in ("kind", "reason", "text"):
                if c[key] and c[key] not in o[key]:
                    o[key] = f"{o[key]}; {c[key]}" if o[key] else c[key]
        else:
            out.append(dict(c))
    return out


def _complement(cuts, duration):
    keep, t = [], 0.0
    for c in cuts:
        if c["start"] > t + 0.01:
            keep.append([round(t, 3), round(c["start"], 3)])
        t = max(t, c["end"])
    if duration > t + 0.01:
        keep.append([round(t, 3), round(duration, 3)])
    return keep


def build(words, labels, rms, duration: float, pace: str = "teaching", lead: float = 0.15, tail: float = 0.35):
    keep_gap = PACE[pace]
    kept = [k for k in range(len(words)) if labels.kept(k)]
    sounds = unworded_sounds(rms, words)
    cuts, markers = [], []
    if not kept:
        return {"cuts": [{"start": 0.0, "end": duration, "action": "cut", "kind": "empty", "reason": "no speech kept",
                          "text": ""}], "keep": [], "markers": [], "sounds": sounds}
    first, last = words[kept[0]], words[kept[-1]]
    head = snap_in(rms, first["start"], 0.0) - lead
    if head > 0.05:
        cuts.append({"start": 0.0, "end": round(head, 3), "action": "cut", "kind": "head", "reason": "before the first kept line",
                     "text": " ".join(w["w"] for w in words[:kept[0]])})
    end = snap_out(rms, last["end"], duration) + tail
    if end < duration - 0.05:
        cuts.append({"start": round(end, 3), "end": duration, "action": "cut", "kind": "tail", "reason": "after the last kept line",
                     "text": " ".join(w["w"] for w in words[kept[-1] + 1:])})
    # Close up everything cut between two kept words, leaving a natural pause.
    for k0, k1 in zip(kept, kept[1:]):
        w0, w1 = words[k0], words[k1]
        between = list(range(k0 + 1, k1))
        snd = [s for s in sounds if s[0] >= w0["end"] - 0.02 and s[1] <= w1["start"] + 0.02]
        if not between and not snd:
            continue
        out = snap_out(rms, w0["end"], w1["start"])
        inn = snap_in(rms, w1["start"], out)
        if snd:   # never leave part of a dropped filler or cough behind
            out, inn = min(out, snd[0][0]), max(inn, min(snd[-1][1], w1["start"] - 0.02))
        if between:   # the cut words themselves must go, however their timings fall
            out = min(out, max(w0["end"], words[between[0]]["start"]))
            inn = max(inn, min(w1["start"] - 0.02, words[between[-1]]["end"]))
        # The pause left behind comes from real silence on each side, never from the cut sound itself.
        a = out + min(keep_gap / 2, quiet_run(rms, out, True))
        b = inn - min(keep_gap / 2, quiet_run(rms, inn, False))
        if b - a < 0.02:
            continue
        kinds = sorted({labels.kind[k] for k in between} | ({"sound"} if snd else set()))
        reasons = [labels.reason[k] for k in between if labels.reason[k]]
        if snd:
            reasons.append("voice with no transcribed word (dropped filler, cough or noise) at " +
                           ", ".join(f"{s[0]:.1f}s" for s in snd))
        cuts.append({"start": round(a, 3), "end": round(b, 3), "action": "cut", "kind": ", ".join(kinds),
                     "reason": "; ".join(dict.fromkeys(reasons)), "text": " ".join(words[k]["w"] for k in between)})
    cuts = _merge(cuts)
    # Long pauses inside what is kept are shortened to the pace setting.
    min_len = keep_gap + 0.25
    for a, b in _complement(cuts, duration):
        for s0, s1 in silences(rms, a, b, min_len):
            cuts.append({"start": round(s0 + keep_gap / 2, 3), "end": round(s1 - keep_gap / 2, 3), "action": "shorten",
                         "kind": "pause", "reason": f"{s1 - s0:.1f}s pause shortened to {keep_gap}s", "text": ""})
            before = [w for w in words if w["end"] <= s0 + 0.3 and labels.kept(w["i"])]
            if before and before[-1]["question"] and s1 - s0 >= 1.0:
                markers.append({"time": round(s0, 3), "kind": "pause", "text": before[-1]["w"],
                                "reason": f"{s1 - s0:.1f}s pause after a question was shortened; restore it if it was for effect"})
    cuts = _merge(cuts)
    for k, w in enumerate(words):
        if labels.action[k] == "marker":
            ctx = " ".join(x["w"] for x in words[max(0, k - 3):k + 4])
            markers.append({"time": round(w["start"], 3), "kind": labels.kind[k], "text": ctx, "reason": labels.reason[k]})
    markers.sort(key=lambda m: m["time"])
    return {"cuts": cuts, "keep": _complement(cuts, duration), "markers": markers, "sounds": sounds}
