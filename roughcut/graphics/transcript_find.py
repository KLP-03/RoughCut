"""Find when a phrase is spoken, using the word timings in a transcript.json made with word timestamps."""
import json
import re
from pathlib import Path


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower().replace("’", "'"))


class Transcript:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        self.segments = data["segments"] if isinstance(data, dict) else data
        self.words = [{"w": _norm(w["w"]), "raw": w["w"], "start": w["start"], "end": w["end"]}
                      for s in self.segments for w in s.get("words", []) if _norm(w["w"])]

    def find(self, phrase: str, after: float = 0.0, before: float | None = None):
        """Start and end time (seconds) of the first time `phrase` is spoken after `after`, or None."""
        want = [_norm(w) for w in phrase.split() if _norm(w)]
        n = len(want)
        for i, w in enumerate(self.words):
            if w["start"] < after or (before is not None and w["start"] > before):
                continue
            if [x["w"] for x in self.words[i:i + n]] == want:
                return self.words[i]["start"], self.words[i + n - 1]["end"]
        return None

    def sentence_end(self, t: float) -> float:
        """End time of the segment (roughly a sentence) that contains time t."""
        for s in self.segments:
            if s["start"] <= t <= s["end"] + 0.05:
                return s["end"]
        return t
