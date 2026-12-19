"""Find audience laughter in a stand-up set, so comedy mode can pick jokes by how hard they landed.

Whisper drops laughter, so a transcript alone can't tell a joke that killed from one that bombed. The comic's voice
and the room share one audio track (an on-camera shotgun mic), so we listen to that track directly:

- PANNS (Cnn14, trained on AudioSet) scores laughter in 1 s windows. Optional: pip install -e ".[comedy]"
- Without it, a loudness fallback scores the gaps where Whisper hears no one talking.

Either way the per-window scores become laugh events, each sized small, medium or big against the rest of the set,
so a quiet room and a hot room are judged fairly.
"""
import json
from pathlib import Path

import numpy as np

PANNS_RATE = 32000
WINDOW = 1.0   # seconds of audio per score
HOP = 0.25     # seconds between scores
THRESHOLD = 0.2

# AudioSet labels that mean "the room is laughing", with a lower weight for applause and cheering,
# which follow a joke but also happen for other reasons (walk-ons, callbacks to the host).
LAUGH_LABELS = {"Laughter": 1.0, "Belly laugh": 1.0, "Chuckle, chortle": 1.0, "Giggle": 1.0, "Snicker": 1.0,
                "Applause": 0.6, "Cheering": 0.6}

SIZE_COLORS = {"small": "Green", "medium": "Yellow", "big": "Red"}  # Resolve marker colors


# ---- scores per window -------------------------------------------------------------------------------------------

def label_indices(labels: list[str]) -> dict[int, float]:
    """{AudioSet index: weight} for the laugh labels, found by name so a relabeled checkpoint can't shift them."""
    lookup = {name.lower(): i for i, name in enumerate(labels)}
    found = {lookup[name.lower()]: w for name, w in LAUGH_LABELS.items() if name.lower() in lookup}
    if not found:
        raise ValueError("none of the laugh labels are in this model's label list")
    return found


def windows(n_samples: int, rate: int, win: float = WINDOW, hop: float = HOP):
    """Start sample of each window, and the time (seconds) each score stands for: the window's center."""
    w, h = int(win * rate), int(hop * rate)
    starts = np.arange(0, max(n_samples - w, 0) + 1, h)
    return starts, (starts + w / 2) / rate


PANNS_DIR = Path.home() / "panns_data"  # where panns-inference looks for its files
PANNS_FILES = {
    "class_labels_indices.csv": "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
    "Cnn14_mAP=0.431.pth": "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",
}


def ensure_panns_files() -> Path:
    """Download the AudioSet label list and the Cnn14 checkpoint (about 330 MB) once, into ~/panns_data.

    panns-inference fetches these itself with `wget`, which macOS doesn't have, and it fetches the label list the
    moment it is imported. Getting them first with Python's own downloader means the import just finds them.
    """
    import urllib.request

    PANNS_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in PANNS_FILES.items():
        dest = PANNS_DIR / name
        big = name.endswith(".pth")
        if dest.exists() and (not big or dest.stat().st_size > 3e8):
            continue
        print(f"  downloading {name} for laugh detection (one time{', about 330 MB' if big else ''})")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    return PANNS_DIR / "Cnn14_mAP=0.431.pth"


class _old_checkpoints_allowed:
    """Let panns-inference load the official Cnn14 checkpoint on PyTorch 2.6+.

    PyTorch 2.6 made torch.load refuse checkpoints saved in the old (pre-1.6) format unless weights_only=False,
    and panns-inference doesn't pass it. The file is the PANNS authors' own release, downloaded from their Zenodo
    record, so loading it the old way is safe. torch.load goes back to normal as soon as the model is built.
    """

    def __enter__(self):
        import torch

        self._torch, self._load = torch, torch.load

        def load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return self._load(*args, **kwargs)

        torch.load = load

    def __exit__(self, *exc):
        self._torch.load = self._load
        return False


def panns_scores(audio: np.ndarray, device: str = "cpu", batch: int = 32):
    """Laugh probability per window with PANNS Cnn14. Raises ImportError when panns-inference isn't installed."""
    checkpoint = ensure_panns_files()
    from panns_inference import AudioTagging, labels  # optional extra: pip install -e ".[comedy]"

    with _old_checkpoints_allowed():
        tagger = AudioTagging(checkpoint_path=str(checkpoint), device=device)
    idx = label_indices(list(labels))
    cols, weights = list(idx), np.array(list(idx.values()), dtype=np.float32)
    starts, times = windows(len(audio), PANNS_RATE)
    w = int(WINDOW * PANNS_RATE)
    scores = np.zeros(len(starts), dtype=np.float32)
    for k in range(0, len(starts), batch):
        chunk = np.stack([np.pad(audio[s : s + w], (0, max(0, w - len(audio[s : s + w])))) for s in starts[k : k + batch]])
        clipwise, _embedding = tagger.inference(chunk)
        scores[k : k + len(chunk)] = (np.asarray(clipwise)[:, cols] * weights).max(axis=1)
        print(f"\r  listening for laughs {times[min(k + batch, len(times)) - 1]:7.1f}s", end="", flush=True)
    print()
    return times, scores


def loudness_scores(audio: np.ndarray, rate: int, segs: list[dict]):
    """Fallback without PANNS: how loud the room is while no one is talking, scaled 0 to 1 within this set.

    Laughter is the loudest thing in a set's speech gaps; dead air is the quietest. Each gap window is placed between
    the set's quiet floor (median gap loudness) and its loud ceiling (95th percentile), so the same threshold works
    in a small room and a big one. Windows during speech score 0: there, the comic's voice would swamp the signal.
    """
    starts, times = windows(len(audio), rate)
    w = int(WINDOW * rate)
    rms = np.array([np.sqrt(np.mean(np.square(audio[s : s + w])) + 1e-12) for s in starts])
    db = 20 * np.log10(rms + 1e-12)
    talking = np.zeros(len(times), dtype=bool)
    for s in segs:
        talking |= (times >= s["start"]) & (times <= s["end"])
    gaps = db[~talking]
    if gaps.size < 4:
        return times, np.zeros(len(times), dtype=np.float32)
    floor, ceil = np.percentile(gaps, 50), np.percentile(gaps, 95)
    scores = np.clip((db - floor) / max(ceil - floor, 1e-6), 0, 1)
    scores[talking] = 0
    return times, scores.astype(np.float32)


# ---- events ------------------------------------------------------------------------------------------------------

def smooth(scores: np.ndarray, k: int = 3) -> np.ndarray:
    """Moving average over k windows, so one noisy window can't start or split a laugh."""
    if k <= 1 or len(scores) < k:
        return np.asarray(scores, dtype=float)
    return np.convolve(scores, np.ones(k) / k, mode="same")


def find_events(times, scores, threshold: float = THRESHOLD, hop: float = HOP, merge_gap: float = 0.5,
                min_dur: float = 0.4, smooth_k: int = 3) -> list[dict]:
    """Laugh events from per-window scores: smooth, threshold, merge gaps under merge_gap, drop events under min_dur.

    Each event covers its windows' centers plus half a hop each side, and carries
    score = duration x mean probability, so a long solid laugh outranks a short sharp one.
    """
    times, raw = np.asarray(times, dtype=float), np.asarray(scores, dtype=float)
    if len(times) == 0:
        return []
    sm = smooth(raw, smooth_k)
    on = sm >= threshold
    runs, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for a, b in runs:  # join runs separated by a short dip (a breath in the middle of a laugh)
        if merged and times[a] - times[merged[-1][1]] - hop <= merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    events = []
    for a, b in merged:
        start, end = max(0.0, times[a] - hop / 2), times[b] + hop / 2
        if end - start < min_dur:
            continue
        mean = float(sm[a : b + 1].mean())
        events.append({"start": round(start, 2), "end": round(end, 2), "duration": round(end - start, 2),
                       "peak": round(float(raw[a : b + 1].max()), 3), "score": round((end - start) * mean, 3)})
    return size_events(events)


def size_events(events: list[dict]) -> list[dict]:
    """Label each event small, medium or big by its score's rank within this set: top quarter big, bottom 40% small."""
    order = sorted(range(len(events)), key=lambda i: events[i]["score"])
    for rank, i in enumerate(order):
        pct = (rank + 0.5) / len(events)
        events[i]["size"] = "big" if pct >= 0.75 else "medium" if pct >= 0.4 else "small"
    return events


# ---- detection with a cache --------------------------------------------------------------------------------------

def detect(path: str, segs: list[dict], out: Path | None = None, threshold: float = THRESHOLD,
           use_panns: bool = True) -> dict:
    """Laugh events for a video, using <out>/laughs.json when it already holds scores from the same method.

    The cache keeps the per-window scores, so re-running with a different --laugh-threshold takes no time.
    Returns {"method", "threshold", "events", "times", "scores"}.
    """
    cache = Path(out) / "laughs.json" if out else None
    want = "panns" if use_panns else "loudness"
    data = None
    if cache and cache.exists():
        old = json.loads(cache.read_text())
        if old.get("method") == want or (use_panns and old.get("method") == "loudness" and not _panns_available()):
            data = old
            print(f"  reusing laugh scores from {cache}")
    if data is None:
        from .transcribe import load_audio

        if use_panns and _panns_available():
            try:
                times, scores = panns_scores(load_audio(path, sample_rate=PANNS_RATE))
                data = {"method": "panns"}
            except Exception as e:  # no network for the first download, or torch trouble: still finish the set
                print(f"  laugh detection: PANNS failed ({e}); using the loudness fallback")
        elif use_panns:
            print('  laugh detection: using the loudness fallback (for the PANNS laugh model: pip install -e ".[comedy]")')
        else:
            print("  laugh detection: using the loudness fallback (--no-panns)")
        if data is None:
            rate = 16000
            times, scores = loudness_scores(load_audio(path, sample_rate=rate), rate, segs)
            data = {"method": "loudness"}
        data.update({"hop": HOP, "window": WINDOW, "times": [round(float(t), 3) for t in times],
                     "scores": [round(float(s), 4) for s in scores]})
    data["threshold"] = threshold
    data["events"] = find_events(data["times"], data["scores"], threshold, hop=data.get("hop", HOP))
    if cache:
        cache.write_text(json.dumps(data))
    return data


def load(path: str, threshold: float | None = None) -> dict:
    """Read a laughs.json (optionally re-thresholding its scores)."""
    data = json.loads(Path(path).read_text())
    if threshold is not None and data.get("scores"):
        data["threshold"] = threshold
        data["events"] = find_events(data["times"], data["scores"], threshold, hop=data.get("hop", HOP))
    return data


def _panns_available() -> bool:
    """True when panns-inference and torch are installed. Checked without importing panns_inference, because
    importing it starts a download."""
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("panns_inference", "torch"))


# ---- laughs and the transcript -----------------------------------------------------------------------------------

def attach(segs: list[dict], events: list[dict], after: float = 1.5) -> dict[int, list[dict]]:
    """{segment index: [laugh events]}: each laugh goes to the segment it follows, meaning the laugh starts during
    that segment or within `after` seconds of its end. When several qualify, the latest segment wins."""
    out: dict[int, list[dict]] = {}
    for ev in events:
        best = None
        for i, s in enumerate(segs):
            if s["start"] <= ev["start"] <= s["end"] + after:
                best = i
            elif s["start"] > ev["start"]:
                break
        if best is not None:
            out.setdefault(best, []).append(ev)
    return out


def drop_laugh_words(segs: list[dict], events: list[dict], inside: float = 0.6, max_len: float = 2.0,
                     max_words: int = 4, min_logprob: float = -1.0, max_no_speech: float = 0.5) -> list[dict]:
    """Remove lines Whisper probably invented during laughter.

    A line is dropped only when all three hold: at least `inside` of it overlaps laughs, it is short (max_len seconds
    or max_words words), and Whisper itself was unsure of it (average log probability under min_logprob, or no-speech
    probability over max_no_speech). Comics talk over their laughs, so a confident line inside a laugh is real speech
    and stays. Transcripts made before Whisper's confidence was saved have no such evidence, so nothing is dropped.
    Ids are renumbered so the transcript stays 0..n-1.
    """
    kept = []
    for s in segs:
        d = max(s["end"] - s["start"], 1e-6)
        overlap = sum(max(0.0, min(s["end"], e["end"]) - max(s["start"], e["start"])) for e in events)
        short = d <= max_len or len(s["text"].split()) <= max_words
        unsure = s.get("logprob", 0.0) < min_logprob or s.get("no_speech", 0.0) > max_no_speech
        if overlap / d >= inside and short and unsure:
            continue
        kept.append(s)
    return [dict(s, id=i) for i, s in enumerate(kept)]


def annotate(segs: list[dict], events: list[dict]) -> str:
    """The transcript Claude reads in comedy mode: each line, then a [LAUGH 3.1s big] line for each laugh it got."""
    laughs = attach(segs, events)
    lines = []
    for i, s in enumerate(segs):
        lines.append(f"[{s['id']}] {s['start']:.1f}-{s['end']:.1f}: {s['text']}")
        lines += [f"[LAUGH {e['duration']:.1f}s {e['size']}]" for e in laughs.get(i, [])]
    return "\n".join(lines)


def extend_ends(clips: list[dict], segs: list[dict], events: list[dict], pad: float = 0.5, cap: float = 2.5,
                media_end: float | None = None) -> list[dict]:
    """Let each clip run through its last laugh: end = last laugh end + pad, at most `cap` seconds past the speech.

    The laugh tail is the payoff, so cutting on the last word kills the joke. The speech end is kept as
    clip["speech_end"] (captions stop there) and the clip's laughs are listed in clip["laughs"].
    """
    laughs = attach(segs, events)
    for c in clips:
        speech_end = segs[c["end_segment"]]["end"]
        mine = [e for i in range(c["start_segment"], c["end_segment"] + 1) for e in laughs.get(i, [])]
        end = speech_end
        if mine:
            end = min(max(speech_end, max(e["end"] for e in mine) + pad), speech_end + cap)
        if media_end is not None:
            end = min(end, media_end)
        c["speech_end"] = speech_end
        c["end"] = round(end, 3)
        c["duration"] = round(c["end"] - c["start"], 2)
        c["laughs"] = [dict(e) for e in mine if e["start"] < c["end"]]
    return clips


def stats(events: list[dict], duration: float) -> dict:
    """Numbers for the set's README: laughs per minute, big laughs, and when the biggest one hit."""
    biggest = max(events, key=lambda e: e["score"]) if events else None
    return {"count": len(events), "per_minute": round(len(events) / (duration / 60), 1) if duration else 0.0,
            "big": sum(e["size"] == "big" for e in events),
            "biggest_at": biggest["start"] if biggest else None, "biggest_len": biggest["duration"] if biggest else None}
