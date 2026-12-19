"""Pick the strongest moments: an LLM when an API key is set, a transparent heuristic otherwise."""
import json
import os
import re

DEFAULT_MODEL = os.environ.get("ROUGHCUT_MODEL", "claude-sonnet-5-5")

PROMPT = """You are an expert social video editor. Below is a transcript

Pick the {n} strongest standalone moments for short-form social clips. Each clip must:
- run between {min_s} and {max_s} seconds (end of last segment minus start of first segment)
- open with a hook that makes sense without context, and end on a complete thought
- if the moment answers a question, start the clip at the question so viewers have context
- not overlap any other clip

For each clip give: start_segment and end_segment (segment numbers), a title of at most 8 words, the hook (the opening line, quoted from the transcript), thumbnail_text (2 to 5 punchy words), and why (one sentence).

Transcript:
{transcript}"""


COMEDY_PROMPT = """You are an expert social video editor cutting a stand-up comedy set into short clips. Below is a
transcript. A line like [LAUGH 3.1s big] after a segment means the audience laughed after it: how long, and how big
compared with the rest of this set (small, medium, big). The laughs are the truth about what worked.

Pick the {n} strongest bits by audience reaction for short-form social clips. Each clip must:
- run between {min_s} and {max_s} seconds (end of last segment minus start of first segment)
- start at the setup: the first line a viewer needs to understand the joke, not at the punchline
- end on the segment that gets the laugh (the clip runs on through the laugh by itself); never end mid-laugh
- prefer runs of follow-up jokes (tags) that each get a laugh over one joke with a long setup
- open with a hook that works without context: the first line should make someone keep watching
- not overlap any other clip

For each clip give: start_segment and end_segment (segment numbers), a title of at most 8 words, the hook (the opening
line, quoted from the transcript), thumbnail_text (2 to 5 punchy words), and why (one sentence naming the laughs it
gets).

Transcript:
{transcript}"""


def _duration(segs, a, b):
    return segs[b]["end"] - segs[a]["start"]


def _valid(segs, picks, min_s, max_s):
    out, used = [], []
    for p in picks:
        try:
            a, b = int(p["start_segment"]), int(p["end_segment"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= a <= b < len(segs)):
            continue
        d = _duration(segs, a, b)
        if d < min_s * 0.8 or d > max_s * 1.2:
            continue
        if any(not (b < ua or a > ub) for ua, ub in used):
            continue
        used.append((a, b))
        out.append(_clip(segs, a, b, p.get("title"), p.get("hook"), p.get("thumbnail_text"), p.get("why"), "llm"))
    return out


def _clip(segs, a, b, title=None, hook=None, thumb=None, why=None, source="heuristic"):
    first = segs[a]["text"]
    return {
        "start_segment": a,
        "end_segment": b,
        "start": segs[a]["start"],
        "end": segs[b]["end"],
        "duration": round(_duration(segs, a, b), 2),
        "title": (title or _short(first, 10)).strip(),
        "hook": (hook or first).strip(),
        "thumbnail_text": (thumb or " ".join(re.sub(r"[^\w\s']", "", first).split()[:4])).strip(),
        "why": why or "",
        "picked_by": source,
        "text": " ".join(s["text"] for s in segs[a : b + 1]),
    }


def _short(text, max_words):
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + "..."


CLIPS_SCHEMA = {
    "type": "object",
    "properties": {
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_segment": {"type": "integer"},
                    "end_segment": {"type": "integer"},
                    "title": {"type": "string"},
                    "hook": {"type": "string"},
                    "thumbnail_text": {"type": "string"},
                    "why": {"type": "string"},
                },
                "required": ["start_segment", "end_segment", "title", "hook", "thumbnail_text", "why"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["clips"],
    "additionalProperties": False,
}


def pick_with_llm(segs, n, min_s, max_s, model=DEFAULT_MODEL, laughs=None):
    import anthropic  # imported lazily so the heuristic path has no dependency

    if laughs is not None:  # comedy mode: Claude sees where the room laughed and how hard
        from .laughs import annotate
        transcript, prompt = annotate(segs, laughs), COMEDY_PROMPT
    else:
        transcript, prompt = "\n".join(f"[{s['id']}] {s['start']:.1f}-{s['end']:.1f}: {s['text']}" for s in segs), PROMPT
    msg = anthropic.Anthropic().messages.create(
        model=model,
        max_tokens=16000,
        # Structured outputs: Claude's reply is guaranteed to be JSON matching CLIPS_SCHEMA.
        output_config={"format": {"type": "json_schema", "schema": CLIPS_SCHEMA}},
        messages=[{"role": "user", "content": prompt.format(n=n, min_s=min_s, max_s=max_s, transcript=transcript)}],
    )
    raw = "".join(getattr(block, "text", "") for block in msg.content if getattr(block, "type", "") == "text")
    stop = getattr(msg, "stop_reason", None)
    if stop not in (None, "end_turn"):
        raise ValueError(f"Claude stopped early (stop_reason: {stop}); its reply began: {raw[:200]!r}")
    try:
        return json.loads(raw)["clips"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return parse_llm_json(raw)


def parse_llm_json(raw: str):
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("model did not return a JSON array")
    return json.loads(raw[start : end + 1])


HOOK_WORDS = re.compile(r"\b(why|how|secret|mistake|never|always|actually|biggest|first|best|worst|truth|problem|fast|faster)\b", re.I)


def _score(segs, a, b):
    text = " ".join(s["text"] for s in segs[a : b + 1])
    words = len(text.split())
    d = _duration(segs, a, b)
    pace = words / d if d else 0  # dense, energetic speech
    first = segs[a]["text"]
    score = min(pace, 3.5)
    score += 1.0 if "?" in first else 0
    score += 0.5 * len(HOOK_WORDS.findall(first))
    score += 0.3 * len(re.findall(r"\d", text[:200])) ** 0.5  # numbers and specifics
    score += 0.5 if segs[b]["text"].rstrip().endswith((".", "!", "?")) else -0.5
    return score


def pick_heuristic(segs, n, min_s, max_s):
    candidates = []
    for a in range(len(segs)):
        for b in range(a, len(segs)):
            d = _duration(segs, a, b)
            if d > max_s:
                break
            if d >= min_s:
                candidates.append((_score(segs, a, b), a, b))
    candidates.sort(reverse=True)
    picks, used = [], []
    for _score_val, a, b in candidates:
        if any(not (b < ua or a > ub) for ua, ub in used):
            continue
        used.append((a, b))
        picks.append(_clip(segs, a, b))
        if len(picks) == n:
            break
    return picks


def _comedy_score(segs, a, b, by_seg, events):
    """Total laugh score in the window, plus the closing laugh again when it's big (end on the payoff), halved when
    the window opens while the room is still laughing at the joke before (a clip that starts mid-laugh)."""
    mine = [e for i in range(a, b + 1) for e in by_seg.get(i, [])]
    total = sum(e["score"] for e in mine)
    if not total:
        return 0.0
    closing = [e for e in by_seg.get(b, []) if e["size"] == "big"]
    total += max((e["score"] for e in closing), default=0.0)
    if any(e["start"] < segs[a]["start"] < e["end"] for e in events):
        total *= 0.5
    return total


def pick_comedy_heuristic(segs, n, min_s, max_s, events):
    """Without Claude: rank every window by its laughs. Ties go to the denser window (more laugh per second)."""
    from .laughs import attach

    by_seg = attach(segs, events)
    candidates = []
    for a in range(len(segs)):
        for b in range(a, len(segs)):
            d = _duration(segs, a, b)
            if d > max_s:
                break
            if d >= min_s:
                sc = _comedy_score(segs, a, b, by_seg, events)
                if sc > 0:
                    candidates.append((sc, sc / d, a, b))
    candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
    picks, used = [], []
    for _sc, _density, a, b in candidates:
        if any(not (b < ua or a > ub) for ua, ub in used):
            continue
        used.append((a, b))
        count = sum(len(by_seg.get(i, [])) for i in range(a, b + 1))
        picks.append(_clip(segs, a, b, why=f"{count} laugh{'s' if count != 1 else ''}", source="comedy heuristic"))
        if len(picks) == n:
            break
    return picks


def pick_moments(segs, n=5, min_s=15, max_s=60, use_llm=True, model=DEFAULT_MODEL, laughs=None):
    """Pick n clips. With laughs (comedy mode), picks follow the audience's laughter and each clip's end is
    extended through its last laugh after validation."""
    picks = []
    if use_llm:
        try:
            picks = _valid(segs, pick_with_llm(segs, n, min_s, max_s, model, laughs=laughs), min_s, max_s)
            if not picks:
                print("  LLM picks did not pass validation; falling back to the heuristic.")
        except Exception as e:  # missing credentials, network, or parsing problems should never stop the edit
            if "authentication" in str(e).lower():
                print("  No Claude credentials found (run `ant auth login`, or set ANTHROPIC_API_KEY); using the built-in heuristic.")
            else:
                print(f"  LLM selection failed ({e}); falling back to the heuristic.")
    if not picks:
        if laughs is not None:
            picks = pick_comedy_heuristic(segs, n, min_s, max_s, laughs)
            if not picks:
                print("  No laughs to rank by; using the standard heuristic.")
        if not picks:
            picks = pick_heuristic(segs, n, min_s, max_s)
    if laughs is not None and 0 < len(picks) < n:
        # Some of Claude's picks failed the checks: fill the gap from the laugh ranking, without overlapping its picks.
        used = [(p["start_segment"], p["end_segment"]) for p in picks]
        for extra in pick_comedy_heuristic(segs, n * 3, min_s, max_s, laughs):
            a, b = extra["start_segment"], extra["end_segment"]
            if any(not (b < ua or a > ub) for ua, ub in used):
                continue
            picks.append(extra)
            used.append((a, b))
            if len(picks) == n:
                break
    if laughs is not None:
        from .laughs import extend_ends
        extend_ends(picks, segs, laughs)
    return sorted(picks, key=lambda c: c["start"])
