"""Words and sentences from a word-timed transcript, with the bits the rules need."""
import re

HARD_FILLERS = {"um", "umm", "ummm", "uh", "uhh", "uhm", "er", "erm", "ah", "ahh", "hmm", "mm", "mhm"}

_strip = re.compile(r"[^\w']+")


def norm(text: str) -> str:
    """Lowercase, no punctuation, curly apostrophes straightened: "Um," -> "um", "You've" -> "you've"."""
    return _strip.sub("", text.replace("’", "'").lower())


def flatten(segments: list[dict]) -> list[dict]:
    """Every word in time order as {i, w, n, start, end, p, comma, stop, question, trail}."""
    out = []
    for s in segments:
        for w in s.get("words", []):
            raw = w.get("w", w.get("word", "")).strip()
            if not raw:
                continue
            out.append({
                "i": len(out), "w": raw, "n": norm(raw), "start": float(w["start"]), "end": float(w["end"]),
                "p": float(w.get("p", w.get("probability", 1.0))),
                "comma": raw.endswith(","), "question": raw.endswith("?"),
                "trail": raw.endswith("...") or raw.endswith("…"),
                "stop": raw.endswith((".", "?", "!", "…")),
            })
    # Whisper often gives a filler no length ("Um" from 108.87 to 108.87). Stretch such words up to the next
    # word, at most 0.6s, so cuts and checks have something to work with.
    for a, b in zip(out, out[1:] + [None]):
        if a["end"] - a["start"] < 0.05:
            a["end"] = round(min(a["start"] + 0.6, (b["start"] - 0.02) if b else a["start"] + 0.6), 3)
    return out


def sentences(words: list[dict], max_gap: float = 1.5) -> list[list[int]]:
    """Word indexes grouped into sentences: split after . ? ! ... and at long silences."""
    out, cur = [], []
    for k, w in enumerate(words):
        if cur and w["start"] - words[cur[-1]]["end"] > max_gap:
            out.append(cur)
            cur = []
        cur.append(k)
        if w["stop"]:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def is_hard_filler(w: dict) -> bool:
    return w["n"] in HARD_FILLERS
