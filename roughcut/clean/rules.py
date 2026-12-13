"""The decisions: every word is kept, cut, or kept with a marker, each with a reason.

Cut only what is safe to cut without looking: hard fillers (um, uh), stutters, restarted phrases, earlier takes
of a sentence that is said again, and spoken cues like "let me try that again". Everything that depends on
meaning (like, so, you know, a reworded retake) is kept and marked for the editor.
"""
from difflib import SequenceMatcher

from .words import is_hard_filler, sentences

CUE_PHRASES = [
    "let me try that again", "let me do that again", "let me say that again", "let me start over", "start over",
    "from the top", "one more time", "let me finish", "take two", "hold on", "sorry about that", "you ready",
    "are we rolling", "we rolling", "let me redo", "do that over", "scratch that",
]
SUBJECTS = {"i", "you", "we", "they", "he", "she", "would", "i'd", "we'd", "you'd", "they'd", "really", "don't",
            "didn't", "doesn't", "will", "to"}
OBJECTS = {"this", "that", "these", "those", "a", "an", "the", "it", "me", "him", "her", "them", "us", "my", "your"}
BE_VERBS = {"it's", "its", "is", "was", "were", "be", "being", "and", "but", "so", "or", "just"}
DETERMINERS = {"what", "this", "that", "the", "a", "an", "some", "any", "which", "that's", "every", "one", "no"}
ADVERB_FILLERS = {"basically", "actually", "literally", "honestly", "anyway", "anyways", "obviously"}


class Labels:
    def __init__(self, words):
        self.words = words
        self.action = ["keep"] * len(words)        # keep | cut | marker
        self.kind = [""] * len(words)
        self.reason = [""] * len(words)

    def cut(self, k, kind, reason):
        if self.action[k] != "cut":
            self.action[k], self.kind[k], self.reason[k] = "cut", kind, reason

    def mark(self, k, kind, reason):
        if self.action[k] == "keep":
            self.action[k], self.kind[k], self.reason[k] = "marker", kind, reason

    def kept(self, k):
        return self.action[k] != "cut"


def _gap_before(words, k):
    return words[k]["start"] - words[k - 1]["end"] if k > 0 else 99.0


def _gap_after(words, k):
    return words[k + 1]["start"] - words[k]["end"] if k + 1 < len(words) else 99.0


def _content(words, idx):
    return [words[k]["n"] for k in idx if not is_hard_filler(words[k]) and words[k]["n"]]


def stutters(L: Labels):
    w = L.words
    for k in range(len(w) - 1):
        if (w[k]["n"] and w[k]["n"] == w[k + 1]["n"] and not is_hard_filler(w[k])
                and not w[k]["stop"] and w[k + 1]["start"] - w[k]["end"] < 1.2):
            L.cut(k, "stutter", f"repeated word '{w[k]['w']}'")


def restarts(L: Labels, sent: list[int]):
    """A phrase started, abandoned at a comma or pause, and started again: cut the first try."""
    w = L.words
    ns = [w[k]["n"] for k in sent]
    for b in range(1, len(sent)):
        prev = w[sent[b - 1]]
        broke = prev["comma"] or prev["trail"] or is_hard_filler(prev) or _gap_before(w, sent[b]) >= 0.35
        if not broke:
            continue
        for a in range(0, b):
            if a > 0 and not (w[sent[a - 1]]["comma"] or is_hard_filler(w[sent[a - 1]])):
                continue
            n = 0
            while b + n < len(ns) and a + n < b and ns[a + n] == ns[b + n] and ns[a + n]:
                n += 1
            one_word = False
            if n == 1 and b - a <= 2 and b + 1 < len(ns):
                x, y = ns[a + 1], ns[b + 1]
                one_word = is_hard_filler(w[sent[b + 1]]) or (x != y and (y.startswith(x) or x.startswith(y)))
            if n >= 2 or one_word:
                for k in sent[a:b]:
                    L.cut(k, "restart", f"restarted phrase: said again as '{' '.join(x['w'] for x in w[sent[b]:sent[b] + 4])}'")
                break


def _similar(a: list[str], b: list[str]) -> str:
    """'strong', 'weak' or '' for how much sentence a looks like an earlier take of sentence b."""
    if not a or not b:
        return ""
    if a == b:
        return "strong"
    prefix = 0
    while prefix < min(len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    ratio = SequenceMatcher(None, a, b).ratio()
    contained = len(a) >= 2 and any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))
    if prefix >= 3 or ratio >= 0.6 or contained or (prefix == len(a) and len(a) >= 2):
        return "strong"
    if prefix == 2 or ratio >= 0.4:
        return "weak"
    return ""


def cue_words(words) -> set[int]:
    """Indexes of words that are part of a spoken cue, found across sentence breaks ("Let me ... finish this")."""
    ns = [w["n"] for w in words]
    hits = set()
    for cue in CUE_PHRASES:
        c = cue.split()
        for i in range(len(ns) - len(c) + 1):
            if ns[i:i + len(c)] == c:
                hits.update(range(i, i + len(c)))
    return hits


def is_cue(words, idx, hits=None) -> bool:
    """A short sentence that is mostly a spoken cue."""
    hits = cue_words(words) if hits is None else hits
    content = [k for k in idx if not is_hard_filler(words[k])]
    if not 0 < len(content) <= 8:
        return False
    text = " ".join(words[k]["n"] for k in content)
    return any(c in text for c in CUE_PHRASES) or sum(k in hits for k in content) >= 0.5 * len(content)


def retakes(L: Labels, sents: list[list[int]], window_s: float = 45.0, window_n: int = 8):
    """Keep the last take. A sentence said again later (same opening, or mostly the same words) is cut;
    one that only partly matches is marked as a possible retake. Off-script sentences sitting between a
    cut take and the take that replaced it are marked too."""
    w = L.words
    hits = cue_words(w)
    cues = [is_cue(w, s, hits) for s in sents]
    for i, s in enumerate(sents):
        if cues[i]:
            for k in s:
                L.cut(k, "cue", "spoken retake cue")
    for i, s in enumerate(sents):
        if cues[i]:
            continue
        a = _content(w, [k for k in s if L.kept(k)])
        best, keeper = "", None
        for j in range(i + 1, min(len(sents), i + 1 + window_n)):
            if w[sents[j][0]]["start"] - w[s[-1]]["end"] > window_s:
                break
            if cues[j]:
                continue
            sim = _similar(a, _content(w, [k for k in sents[j] if L.kept(k)]))
            if sim == "strong":
                best, keeper = "strong", j
                break
            if sim == "weak" and not best:
                best, keeper = "weak", j
        if best == "strong":
            for k in s:
                L.cut(k, "retake", f"earlier take; said again at {w[sents[keeper][0]]['start']:.1f}s")
            # sentences between this take and its replacement that match nothing are likely asides
            for m in range(i + 1, keeper):
                if cues[m] or all(not L.kept(k) for k in sents[m]):
                    continue
                if not any(_similar(_content(w, sents[m]), _content(w, sents[x])) for x in range(m + 1, keeper + 1)):
                    L.mark(sents[m][0], "aside", "between a take and its retake; may be an off-script aside")
        elif best == "weak":
            L.mark(s[0], "retake?", f"may be an earlier take of the line at {w[sents[keeper][0]]['start']:.1f}s")


def repeated_endings(L: Labels, sents: list[list[int]], window_s: float = 10.0):
    """A short line that only repeats the end of the line before ("...their message." "Message.") is usually
    another try at that ending: marked, since only a listen can tell which delivery is better."""
    w = L.words
    for i, s in enumerate(sents):
        c = _content(w, [k for k in s if L.kept(k)])
        if not 0 < len(c) <= 3:
            continue
        for j in range(i - 1, -1, -1):
            if w[s[0]]["start"] - w[sents[j][-1]]["end"] > window_s:
                break
            prev = _content(w, sents[j])
            if len(prev) > len(c) and prev[-len(c):] == c:
                L.mark(s[0], "repeat", f"repeats the end of the line at {w[sents[j][0]]['start']:.1f}s; keep the better delivery")
                break


SETUP_WORDS = {"okay", "ok", "alright", "all", "right", "ready", "rolling", "recording", "action", "go", "cool",
               "good", "we", "are", "you", "here", "start", "starting", "now", "yeah"}


def preroll(L: Labels, sents: list[list[int]]):
    """Short setup lines before the first real one ("Okay, you ready? Alright.") are cut when they are only
    setup words or a cue; any other short opener ("Hi everyone.") is kept and marked."""
    w = L.words
    if not any(len(_content(w, s)) >= 5 for s in sents):
        return
    for s in sents:
        c = _content(w, s)
        if len(c) > 3:
            break
        if all(x in SETUP_WORDS for x in c) or is_cue(w, s):
            for k in s:
                L.cut(k, "pre-roll", "setup talk before the first real line")
        else:
            L.mark(s[0], "opening", "short opening line; may be setup talk")


def soft_fillers(L: Labels, sents: list[list[int]]):
    w = L.words
    first = {s[0] for s in sents}
    for k, x in enumerate(w):
        if not L.kept(k):
            continue
        n, prev, nxt = x["n"], (w[k - 1] if k else None), (w[k + 1] if k + 1 < len(w) else None)
        pn, nn = (prev["n"] if prev else ""), (nxt["n"] if nxt else "")
        starts = k in first or (prev is not None and (prev["comma"] or prev["stop"] or not L.kept(prev["i"])))
        paused = _gap_before(w, k) >= 0.4 or _gap_after(w, k) >= 0.4
        if n == "like":
            if pn in SUBJECTS or (nn in OBJECTS and pn not in BE_VERBS):
                continue
            if x["comma"] or starts or pn in BE_VERBS or (prev and prev["comma"]) or paused:
                L.mark(k, "like", "'like' may be a filler")
        elif n == "so":
            if starts and (x["comma"] or (nxt and (nxt["n"] in {"like", "um", "uh"} or is_hard_filler(nxt)))):
                L.mark(k, "so", "'so' may be a filler")
            elif x["comma"] and not starts:
                L.mark(k, "so", "'so' may be a filler")
        elif n == "you" and nn == "know" and nxt is not None:
            if nxt["comma"] or nxt["question"] or nxt["stop"] or nxt["i"] == len(w) - 1:
                L.mark(k, "you know", "'you know' may be a filler")
        elif n == "i" and nn == "mean" and nxt is not None:
            if nxt["comma"] or nxt["stop"]:
                L.mark(k, "i mean", "'I mean' may be a filler")
        elif n in ADVERB_FILLERS:
            if starts or x["comma"] or (prev and prev["comma"]) or paused:
                L.mark(k, "adverb", f"'{x['w'].strip(',.')}' may be a filler")
        elif n == "right" and (x["question"] or (x["comma"] and nxt is None)):
            L.mark(k, "right?", "tag question; may be a filler")
        elif n in {"kind", "sort"} and nn == "of":
            if pn not in DETERMINERS:
                L.mark(k, "kind of", f"'{n} of' may be a filler")


def low_confidence(L: Labels, threshold: float = 0.1):
    for k, x in enumerate(L.words):
        if L.kept(k) and not is_hard_filler(x) and x["p"] < threshold:
            L.mark(k, "unclear", f"transcriber unsure of '{x['w']}' ({x['p']:.2f}); may be misheard or a filler")


def stretched(L: Labels):
    """A word far longer than its letters need may be hiding an 'uh' the transcriber folded into it."""
    for k, x in enumerate(L.words):
        dur = x["end"] - x["start"]
        if L.kept(k) and dur >= 0.8 and dur > 0.09 * len(x["n"]) + 0.55:
            L.mark(k, "stretched", f"'{x['w']}' runs {dur:.1f}s; may hide a filler")


def decide(words: list[dict]) -> tuple[Labels, list[list[int]]]:
    L = Labels(words)
    sents = sentences(words)
    for k, x in enumerate(words):
        if is_hard_filler(x):
            L.cut(k, "filler", f"'{x['w'].strip(',.')}'")
    preroll(L, sents)
    stutters(L)
    for s in sents:
        restarts(L, s)
    retakes(L, sents)
    for s in sents:  # "Wait, ..." opening a corrected line
        if words[s[0]]["n"] == "wait" and words[s[0]]["comma"]:
            L.cut(s[0], "cue", "'wait' before a correction")
    repeated_endings(L, sents)
    soft_fillers(L, sents)
    low_confidence(L)
    stretched(L)
    return L, sents
