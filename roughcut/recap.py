"""Recap mode: cut a folder of event b-roll to the beat of a song.

    roughcut recap CLIPS_FOLDER --song SONG [--length 23] [--end-card CARD] [--cut auto|beat|2beats|bar] [-o OUT]

What it does, in order:
1. Finds the beats, the drum hits and the song's first drop. The recap starts a bar or so before the drop (or where
   you say with --start); --section loudest uses the loudest stretch instead. The music runs on under the end card
   and fades out.
2. Scores every clip the way the stills finder does (sharp faces, open eyes, exposure), about two frames a second,
   and converts Sony S-Log3 to normal color. Clips longer than --max-minutes (5) are skipped as full recordings.
3. Listens to every clip's own audio for speech and laughter (with the PANNS model from comedy mode, or by loudness
   without it), so stage shots come from stretches where the comic is talking and crowd shots from real laughs.
   Claude looks at one frame from each clip (its biggest laugh, when there is one) and labels it: who is in it,
   whether it is the stage, the crowd or the room, how lively it is, and for crowd shots whether people are visibly
   engaged (laughing, cheering, hands raised in worship), which performer is sitting in it, and how full the room
   looks. Crowd shots where nobody is engaged are left out; ones with a performer in the seats are only used when
   needed, far from that performer's stage shots, so the house looks full of guests.
   With --reference (one or more finished edits) and --prompt (your direction in words), the pace is measured from
   the references and Claude writes a style brief that steers all of the above (see reference.py).
4. Builds the edit the way an editor would: the room during the lead-in, a quick roll call of the comics (a couple
   of frames each) rising into the drop, then shots cut on the drum hits with lengths that vary around 0.8 seconds,
   comics with a crowd reaction every few shots, each reaction right after a stage shot that ends on a punchline
   or a big gesture, favorites allowed back but never within a few shots, each clip used
   once, and the biggest crowd laugh last. Each shot uses the stretch of its clip with the most action that stays
   sharp.
5. Renders a vertical preview (no dialogue, just the song) with the end card, and writes recap.json and README.md.

The source footage is only read.
"""
import argparse
import json
import os
import math
import subprocess
from pathlib import Path

import numpy as np

from . import stills

OUT_W, OUT_H = 1080, 1920
FPS = 24000 / 1001
SHOT_SECONDS = 1.1          # target shot length for the fixed --cut modes; the nearest whole number of beats is used
TARGET_SHOT = 0.8           # --cut auto: shots average about this long, cut on the drum hits
MIN_SHOT, MAX_SHOT = 0.3, 2.0
FINAL_SHOT = 0.9            # the closing shot (the crowd laugh before the end card) holds at least this long
LEAD_BEATS = 5              # beats of lead-in before the drop: room shots, then the roll call
FLASH_BEATS = 2             # the roll call's length, ending on the drop
FLASH_FRAMES = 2            # frames per face in the roll call
REPEAT_GAP = 8              # the same person can come back, but not within this many shots
REUSE_PENALTY = 4.0         # each earlier appearance of a person costs this much: everyone gets a turn first
MAX_HANDOFFS = 3            # host-to-performer hand-offs placed through the edit, at most
MOVE_WEIGHT = 0.5           # how much a shot gains for the person moving (gestures, dancing), on a log scale
TALK_MIN = 0.3              # a stage shot needs the performer speaking or singing at least this much (0 to 1)
PERFORMER_GAP = 8           # a performer seen in the crowd stays at least this many shots from their stage shots
PERFORMER_PENALTY = 10.0    # ...and such crowd shots are only used when there aren't enough others
GUEST_REPEAT_PENALTY = 10.0 # the same guests twice give away a small room: only when there's nothing else
VARIETY = 0.35              # random nudge to each choice, so two runs (or two events) don't cut the same way
EDGE_BONUS = 1.5            # "arrive late, leave early": a shot gains when its action is already going as it
                            # starts and still going as it ends
AUDIO_HOP = 0.5             # seconds between audio scores
EDGE = 0.3                  # seconds skipped at the start and end of every clip (camera start/stop wobble)
CROWD_EVERY = 3             # a crowd reaction after every few stage shots, when there are crowd clips


# ---- the song ----------------------------------------------------------------------------------------------------

def load_song(path: str, sr: int = 22050) -> np.ndarray:
    """The song's audio as mono floats. Works on music videos too: only the audio is read."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, stdin=subprocess.DEVNULL).stdout
    if not raw:
        raise SystemExit(f"Couldn't read any audio from {path}.")
    return np.frombuffer(raw, np.float32)


def analyze(y: np.ndarray, sr: int = 22050) -> dict:
    """Beats, bar starts and loudness over time."""
    import librosa

    hop = 512
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop)
    beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    strength = onset[np.clip(beat_frames, 0, len(onset) - 1)] if len(beat_frames) else np.array([])
    peaks = librosa.onset.onset_detect(onset_envelope=onset, sr=sr, hop_length=hop)
    hit_t = librosa.frames_to_time(peaks, sr=sr, hop_length=hop)
    ref = float(np.percentile(onset[peaks], 95)) if len(peaks) else 1.0
    hits = [(round(float(t), 4), round(float(min(onset[p] / (ref or 1.0), 1.5)), 3)) for t, p in zip(hit_t, peaks)]
    return {"tempo": float(np.atleast_1d(tempo)[0]), "beats": [round(float(b), 4) for b in beats],
            "downbeat_phase": downbeat_phase(strength), "rms_times": times, "rms": rms, "hits": hits,
            "duration": len(y) / sr}


def downbeat_phase(strength, beats_per_bar: int = 4) -> int:
    """Which beat of every four starts the bar: the one that hits hardest on average."""
    s = np.asarray(strength, float)
    if len(s) < beats_per_bar * 2:
        return 0
    return int(np.argmax([s[p::beats_per_bar].mean() for p in range(beats_per_bar)]))


def bar_starts(beats, phase: int, beats_per_bar: int = 4) -> list[float]:
    return [b for i, b in enumerate(beats) if i % beats_per_bar == phase]


def loudness(song: dict, a: float, b: float) -> float:
    t, r = song["rms_times"], song["rms"]
    m = (t >= a) & (t < b)
    return float(r[m].mean()) if m.any() else 0.0


def choose_section(song: dict, length: float, start: float | None = None) -> float:
    """Where the recap starts in the song. With --start, the bar start nearest to it. Otherwise the bar start that
    begins the loudest stretch of `length` seconds, with a bonus for starting right where the song kicks in and a
    penalty for starting in a lull."""
    bars = bar_starts(song["beats"], song["downbeat_phase"]) or song["beats"] or [0.0]
    if start is not None:
        return min(bars, key=lambda b: abs(b - start))
    bar_len = (bars[1] - bars[0]) if len(bars) > 1 else 2.0
    ref = float(np.percentile(song["rms"], 90)) or 1.0
    best, best_score = bars[0], -1e9
    for b in bars:
        if b + length > song["duration"] - 0.5:
            break
        body = loudness(song, b, b + length) / ref
        opening = loudness(song, b, b + bar_len) / ref
        before = loudness(song, max(b - bar_len, 0), b) / ref
        score = body + 0.3 * max(opening - before, 0) - 0.5 * max(0.7 * body - opening, 0)
        if score > best_score:
            best, best_score = b, score
    return best


def first_drop(song: dict) -> float | None:
    """The first big lift in the song: the first beat where the next couple of beats are much louder than the bar
    before and loud for the song. Intros, skits and count-ins come before it. None if the song never lifts."""
    beats = song["beats"]
    if len(beats) < 8:
        return None
    beat_len = float(np.median(np.diff(beats)))
    loud = float(np.percentile(song["rms"], 90)) or 1.0
    for b in beats[4:]:
        after = loudness(song, b, b + 2 * beat_len)
        before = loudness(song, b - 4 * beat_len, b)
        if after >= 0.6 * loud and after >= 1.8 * max(before, 1e-6):
            return b
    return None


def plan_section(song: dict, length: float, start: float | None = None, mode: str = "drop") -> tuple[float, float]:
    """Where the recap starts in the song and where its first drop lands, as (start, drop). With --start the drop is
    the start. In drop mode the recap opens LEAD_BEATS before the song's first drop, so the opening shots and the
    roll call build into it; if the song has no clear drop, or in loudest mode, it uses the loudest stretch."""
    if start is not None:
        s0 = choose_section(song, length, start)
        return s0, s0
    beat_len = float(np.median(np.diff(song["beats"]))) if len(song["beats"]) > 1 else 0.5
    if mode == "drop":
        d = first_drop(song)
        if d is not None and d + length <= song["duration"]:
            lead = [b for b in song["beats"] if b < d][-LEAD_BEATS:]
            s0 = lead[0] if len(lead) == LEAD_BEATS else max(d - LEAD_BEATS * beat_len, 0.0)
            return round(s0, 4), d
    s0 = choose_section(song, length)
    return s0, s0


SNARE_LEVEL = 0.75  # an off-beat hit counts as a snare when it's at least this close to the song's strongest ones


def beat_and_snare(song: dict, start: float, end: float) -> list[tuple[float, float]]:
    """Where an editor cuts: on the beat, and on the strongest hits between beats (the snare's off-beat accents),
    wherever the song puts them: halfway in a straight groove, a third and two thirds of the way in a swung or
    triplet one. The weaker, busier hits (hi-hats, ghost notes, rolls) are left out: cutting on those reads as busy.
    Each place gets a weight: a beat with a hit on it is strongest, then a bare beat or a strong snare."""
    beats = list(song["beats"])
    hits = [(t, w) for t, w in song["hits"] if start - 0.1 < t < end + 0.1]
    times = np.array([t for t, _ in hits]) if hits else np.array([])

    def hit_near(t, tol=0.04):
        if not len(times):
            return 0.0
        i = int(np.argmin(np.abs(times - t)))
        return hits[i][1] if abs(times[i] - t) <= tol else 0.0

    out = []
    offbeat = []
    for i, b in enumerate(beats):
        if start < b < end:
            out.append((float(b), 0.85 + 0.15 * min(hit_near(b), 1.0)))
        if i + 1 < len(beats):
            nxt = beats[i + 1]
            span = nxt - b
            for t, w in hits:
                if b + 0.2 * span < t < nxt - 0.2 * span and start < t < end:
                    offbeat.append((t, w))
    if offbeat:
        # the strong off-beat accents, measured against the strongest ones in this stretch of the song (its 90th
        # percentile), so hi-hats and ghost notes stay out however many of them there are
        cut_off = SNARE_LEVEL * float(np.quantile([w for _, w in offbeat], 0.9))
        out += [(float(t), 0.55 + 0.35 * min(w, 1.0)) for t, w in offbeat if w >= cut_off]
    return sorted(out)


def hit_cuts(song: dict, start: float, end: float, target: float | None = None, rng=None,
             style: dict | None = None) -> list[float]:
    """Cut points between start and end, on the beat or on an off-beat snare (see beat_and_snare): from each cut, the
    next one is the place that best balances how hard it hits against how close the shot comes to the target length.
    On-beat places get a small bonus, so the edit locks to the groove and moves to the snare when it lands better.
    Shot lengths vary naturally."""
    style = style or {}
    target = target or style.get("target", TARGET_SHOT)
    lo, hi = style.get("min_shot", MIN_SHOT), style.get("max_shot", MAX_SHOT)
    beats = np.asarray(song["beats"])
    if style.get("on_hits", True):
        hits = beat_and_snare(song, start, end)
    else:   # the references cut on the beat, not on every hit
        hits = [(float(b), 1.0) for b in beats if start < b < end]
    cuts, t = [], start
    while True:
        cands = [(h, w) for h, w in hits if t + lo <= h <= t + hi and h <= end - lo]
        if not cands:
            break
        # each shot aims a little shorter or longer than the target (a held beat here, a quick pair there)
        aim = target * (float(rng.uniform(0.7, 1.45)) if rng is not None else 1.0)

        def value(c):
            h, w = c   # the weight already says how strong a place to cut it is (beat, snare)
            return w - 1.1 * abs((h - t) - aim) / aim
        t = max(cands, key=value)[0]
        cuts.append(round(t, 4))
    while cuts and end - cuts[-1] < max(FINAL_SHOT, lo):   # don't let the closing shot flash by
        cuts.pop()
    return cuts


def beats_per_shot(beat_len: float, cut: str) -> int:
    if cut == "beat":
        return 1
    if cut == "2beats":
        return 2
    if cut == "bar":
        return 4
    return max(1, round(SHOT_SECONDS / beat_len))


def cut_grid(beats, start: float, length: float, per_shot: int, opener_bars: int = 1) -> list[tuple[float, float]]:
    """Shot boundaries on the beat from `start` for `length` seconds. The first shot holds a little longer (it sets
    the scene); the last one runs to the end of the section."""
    bs = [b for b in beats if b >= start - 1e-3 and b <= start + length + 1e-3]
    if not bs:
        return [(start, start + length)]
    marks = [bs[0]]
    i = max(per_shot, 4 * opener_bars) if len(bs) > 8 else per_shot
    while i < len(bs):
        marks.append(bs[i])
        i += per_shot
    end = start + length
    if end - marks[-1] < 0.5 * per_shot * (bs[1] - bs[0] if len(bs) > 1 else 0.5) and len(marks) > 1:
        marks.pop()   # a sliver at the end: let the shot before it run on
    return [(a, b) for a, b in zip(marks, marks[1:] + [end])]


# ---- the clips ---------------------------------------------------------------------------------------------------

def best_window(rows: list[dict], clip_len: float, need: float, avoid=(), mode: str = "stage",
                seen: float | None = None) -> tuple[float, float] | None:
    """The start of the best stretch of `need` seconds in a clip (from its scan rows), and its value. `avoid` lists
    stretches already used. None if nothing fits.

    Every stretch is judged on staying sharp and steady, plus action (the person moving). Then by what it's for:
    stage: the performer must be speaking or singing, or it scores far lower; punch: a stage shot a crowd reaction
    follows, so it gains for ending as a reaction starts (the line lands) or on a big gesture; crowd: whether the
    faces are engaged is Claude's call (laughing, cheering, hands raised in worship...); a reaction the audio can
    hear (laughter, applause) is a bonus, never a requirement, since a room in prayer is silent.

    Arrive late, leave early: a shot gains when its action is already under way as it starts and still going as it
    ends, so a laugh never visibly starts or dies on screen and a gesture is caught mid-flow."""
    lo, hi = EDGE, clip_len - EDGE - need
    if hi < lo:
        return None
    pts = sorted(rows, key=lambda r: r["t"])
    if not pts:
        return (lo, -99.0) if not avoid else None
    best = None
    for start in np.arange(lo, hi + 1e-6, 0.25):
        if any(start < b + 0.5 and start + need > a - 0.5 for a, b in avoid):
            continue
        near = [r for r in pts if start - 0.25 <= r["t"] <= start + need + 0.25]
        if not near:
            continue
        inside = [r["score"] for r in near]
        move = float(np.mean([r.get("move", 0.0) for r in near]))
        # sharp and steady first, then action: someone gesturing or dancing beats someone standing at the mic
        s = float(np.mean(inside)) - 0.3 * float(np.std(inside)) + MOVE_WEIGHT * math.log1p(move)
        talk = float(np.mean([r.get("speech", 1.0) for r in near]))
        if mode in ("stage", "punch"):
            s += 1.5 * talk - (4.0 if talk < TALK_MIN else 0.0)
        if mode == "handoff" and seen is not None:
            # the hand-off itself (the handshake, the hug) has to be in the shot
            s -= 0.0 if start - 0.25 <= seen <= start + need + 0.25 else 6.0 + min(abs(seen - start), 6.0)
        if mode == "punch":
            end = start + need
            landing = [r.get("laugh", 0.0) for r in pts if end - 0.5 <= r["t"] <= end + 1.0]
            peak_move = max((r.get("move", 0.0) for r in near), default=0.0)
            s += 3.0 * (max(landing) if landing else 0.0) + 0.4 * math.log1p(peak_move)
        end = start + need
        before = [r for r in pts if start - 0.75 <= r["t"] < start + 0.1]
        after = [r for r in pts if end - 0.1 < r["t"] <= end + 0.75]
        if mode == "crowd":
            s += 3.0 * float(np.mean([r.get("laugh", 0.0) for r in near]))
            if seen is not None:
                # Claude judged this clip on one frame; use the stretch around that moment, not another part of the
                # clip it never saw (which can be blurred, or the laugh can be over)
                s -= 0.0 if start - 0.25 <= seen <= start + need + 0.25 else 2.5 + 0.5 * min(abs(seen - start), 6.0)
            # in after the laugh has started, out before it fades
            s += EDGE_BONUS * 2 * min(max((r.get("laugh", 0.0) for r in before), default=0.0),
                                      max((r.get("laugh", 0.0) for r in after), default=0.0))
        elif mode in ("stage", "punch"):
            # in on the action: already moving and talking as the shot starts; out before it stops (a punch shot's
            # out point is handled by the landing above, the reaction takes over)
            going_in = min(max((r.get("move", 0.0) for r in before), default=0.0) / 10.0, 1.0)
            going_in *= max((r.get("speech", 1.0) for r in before), default=1.0)
            going_out = 1.0 if mode == "punch" else min(max((r.get("move", 0.0) for r in after), default=0.0) / 10.0, 1.0)
            s += EDGE_BONUS * 0.5 * (going_in + going_out)
        if best is None or s > best[1]:
            best = (round(float(start), 3), round(s, 3))
    if best is None and not avoid:
        return (lo, -99.0)
    return best


# ---- what each clip sounds like ----------------------------------------------------------------------------------

_TAGGER = []


def _panns_tagger():
    """The PANNS audio tagger from comedy mode, loaded once. Raises ImportError without the comedy extra."""
    if not _TAGGER:
        from . import laughs

        checkpoint = laughs.ensure_panns_files()
        from panns_inference import AudioTagging, labels

        with laughs._old_checkpoints_allowed():
            tagger = AudioTagging(checkpoint_path=str(checkpoint), device="cpu")
        names = [n.lower() for n in labels]
        # "performing": talking or singing, so a preacher, a host, a comic and a singer all count
        speech = [names.index(n) for n in ("speech", "male speech, man speaking", "female speech, woman speaking",
                                           "conversation", "narration, monologue", "singing", "male singing",
                                           "female singing", "rapping", "choir") if n in names]
        _TAGGER.append((tagger, speech, laughs.label_indices(list(labels))))
    return _TAGGER[0]


def panns_audio(audio: np.ndarray, rate: int) -> dict:
    """Speech and laughter, 0 to 1, about every AUDIO_HOP seconds."""
    from . import laughs

    tagger, speech_cols, laugh_idx = _panns_tagger()
    starts, times = laughs.windows(len(audio), rate, 1.0, AUDIO_HOP)
    w = rate
    cols, weights = list(laugh_idx), np.array(list(laugh_idx.values()), dtype=np.float32)
    speech, laugh = [], []
    for k in range(0, len(starts), 32):
        chunk = np.stack([np.pad(audio[a:a + w], (0, max(0, w - len(audio[a:a + w])))) for a in starts[k:k + 32]])
        probs, _ = tagger.inference(chunk)
        probs = np.asarray(probs)
        speech += list(probs[:, speech_cols].max(axis=1)) if speech_cols else [0.0] * len(chunk)
        laugh += list((probs[:, cols] * weights).max(axis=1))
    return {"t": [round(float(t), 3) for t in times], "speech": [round(float(x), 3) for x in speech],
            "laugh": [round(float(x), 3) for x in laugh], "by": "PANNS"}


def loudness_audio(audio: np.ndarray, rate: int) -> dict:
    """Without PANNS: the comic's mic is the loudest steady thing in a stage clip, so loudness against the clip's
    own quiet floor stands in for speech. Laughter can't be told apart this way, so it scores 0."""
    from . import laughs

    starts, times = laughs.windows(len(audio), rate, 1.0, AUDIO_HOP)
    rms = np.array([np.sqrt(np.mean(np.square(audio[a:a + rate])) + 1e-12) for a in starts]) if len(starts) else []
    db = 20 * np.log10(np.asarray(rms) + 1e-12)
    lo, hi = (np.percentile(db, 20), np.percentile(db, 90)) if len(db) else (0, 1)
    speech = np.clip((db - lo) / max(hi - lo, 3.0), 0, 1) if len(db) else []
    return {"t": [round(float(t), 3) for t in times], "speech": [round(float(x), 3) for x in speech],
            "laugh": [0.0] * len(times), "by": "loudness"}


AUDIO_VERSION = 1


def clip_audio(video: str, cache_dir: Path, use_panns: bool = True) -> dict:
    """Speech and laughter through a clip, saved next to the scan cache so reruns skip it."""
    import os

    from .transcribe import load_audio

    st = os.stat(video)
    key = {"v": AUDIO_VERSION, "size": st.st_size, "mtime": round(st.st_mtime), "panns": bool(use_panns)}
    path = Path(cache_dir) / f"{Path(video).name}.audio.json"
    try:
        saved = json.loads(path.read_text())
        if saved.get("key") == key:
            return saved["audio"]
    except (OSError, ValueError):
        pass
    result = {"t": [], "speech": [], "laugh": [], "by": "none"}
    try:
        rate = 32000 if use_panns else 16000
        audio = load_audio(video, sample_rate=rate)
    except (SystemExit, Exception):   # a clip with no sound: nothing to score, and that's remembered too
        audio = None
    if audio is None:
        pass
    elif use_panns:
        try:
            result = panns_audio(audio, rate)
        except Exception:
            result = None
    if audio is not None and (not use_panns or result is None):
        if use_panns:
            audio = audio[::2]
        result = loudness_audio(audio, 16000)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "audio": result}))
    except OSError:
        pass
    return result


def attach_audio(rows: list[dict], audio: dict) -> None:
    """Give every scan row the speech and laughter at its moment."""
    t = np.asarray(audio.get("t", []), float)
    for r in rows:
        if len(t):
            i = int(np.argmin(np.abs(t - r["t"])))
            r["speech"], r["laugh"] = audio["speech"][i], audio["laugh"][i]
        else:
            r.setdefault("speech", 1.0)   # no audio at all: don't hold it against the clip
            r.setdefault("laugh", 0.0)


TAG_PROMPT = """You are editing a fast recap video of an event (a comedy show, a church service, a concert, a
conference) cut to music, with no dialogue. The {pages} contact sheet(s) show one frame from each of {k} clips, numbered 1 to {k}.
Each tile shows the whole frame with a close-up of the main face underneath (blank when no face was found).

For every clip give:
- kind: "stage" (a performer, speaker, preacher, singer or band), "crowd" (the audience), "room" (the venue, the
  sign, a wide establishing shot with no clear subject) or "other" (unusable: blurred, dark, floor, a mistake)
- person: a short label for who is in it, and the exact same label every time the same person appears, across
  all clips: for stage clips the performer; for crowd clips the most visible guest (same face, same clothes = same
  label, even from another angle); "" for room and other
- energy: 1 to 5, how lively the moment looks (big gestures, laughing, a packed room = high)
- engaged: for crowd clips, true only if faces are clearly, visibly engaged in the moment, in whatever way fits
  the event: laughing, grinning big, cheering, clapping, dancing, singing along, hands raised, eyes closed in worship
  or prayer (not just sitting and watching, looking at a phone or looking away)
- performer: for crowd clips, the person label of a performer from the stage clips who is sitting in this crowd
  shot (same face, same clothes, use the exact same label you gave their stage clips), or "" if none; the recap
  should look like a room full of guests, not performers watching each other
- full: for crowd and room clips, 1 to 5, how packed the room looks
- note: a few words on what it shows"""

TAG_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"number": {"type": "integer"},
                       "kind": {"type": "string", "enum": ["stage", "crowd", "room", "other"]},
                       "person": {"type": "string"}, "energy": {"type": "integer"},
                       "engaged": {"type": "boolean"}, "performer": {"type": "string"},
                       "full": {"type": "integer"}, "note": {"type": "string"}},
        "required": ["number", "kind", "person", "energy", "engaged", "performer", "full", "note"],
        "additionalProperties": False}}},
    "required": ["clips"], "additionalProperties": False,
}


def direction_text(style: dict | None) -> str:
    """The editor's direction and the style brief, as a paragraph for Claude's clip labels."""
    if not style:
        return ""
    parts = []
    if style.get("prompt"):
        parts.append(f"The editor's direction for this recap: {style['prompt'].strip()}")
    if style.get("favor"):
        parts.append("Rate energy higher for: " + "; ".join(style["favor"]) + ".")
    if style.get("avoid"):
        parts.append("Rate energy lower, or mark as other, for: " + "; ".join(style["avoid"]) + ".")
    if style.get("notes"):
        parts.append(f"The feel to aim for: {style['notes']}")
    return ("\n\n" + "\n".join(parts)) if parts else ""


def tag_with_llm(pages, k: int, model: str | None = None, style: dict | None = None) -> list[dict]:
    import base64
    import io

    import anthropic

    from .select import DEFAULT_MODEL

    content = []
    for sheet in pages:
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(buf.getvalue()).decode()}})
    content.append({"type": "text", "text": TAG_PROMPT.format(k=k, pages=len(pages)) + direction_text(style)})
    msg = anthropic.Anthropic().messages.create(
        model=model or DEFAULT_MODEL, max_tokens=16000,
        output_config={"format": {"type": "json_schema", "schema": TAG_SCHEMA}},
        messages=[{"role": "user", "content": content}])
    raw = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
    return json.loads(raw)["clips"]


def apply_tags(clips: list[dict], tags: list[dict]) -> None:
    """Copy Claude's labels onto the clips (by number), ignoring numbers out of range and keeping sane values."""
    for t in tags:
        try:
            i = int(t["number"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < len(clips):
            c = clips[i]
            kind = t.get("kind")
            c["kind"] = kind if kind in ("stage", "crowd", "room", "other") else "stage"
            c["person"] = str(t.get("person") or "") or (c["name"] if c["kind"] == "stage" else "")
            try:
                c["energy"] = min(5, max(1, int(t.get("energy", 3))))
            except (TypeError, ValueError):
                c["energy"] = 3
            c["note"] = str(t.get("note", ""))
            c["engaged"] = bool(t.get("engaged", t.get("laughing", c["kind"] != "crowd")))
            p = t.get("performer", "")
            c["performer"] = ("performer" if p is True else str(p or "").strip()) if c["kind"] == "crowd" else ""
            try:
                c["full"] = min(5, max(1, int(t.get("full", 3))))
            except (TypeError, ValueError):
                c["full"] = 3
            if c["kind"] == "crowd" and not c["engaged"]:
                c["kind"] = "other"   # nobody visibly engaged: keep it out of the recap
                c["note"] = (c["note"] + "; left out: nobody visibly engaged").strip("; ")


# ---- hand-offs: the host bringing each act on ---------------------------------------------------------------------

HANDOFF_PROMPT = """You are editing a recap of a live event (a comedy show, a church service, a concert). Each numbered
tile is a moment from a stage clip, often the start of a performer's time on stage. Which tiles show a hand-off:
the host (or MC, or worship leader) greeting the next performer on stage, shaking hands, hugging, dapping up,
passing the mic, or one walking off as the other arrives? Two people on stage interacting is the sign; one person
alone at the mic is not. Only list clear hand-offs, with a few words on what each shows."""

HANDOFF_SCHEMA = {
    "type": "object",
    "properties": {"handoffs": {"type": "array", "items": {
        "type": "object", "properties": {"number": {"type": "integer"}, "note": {"type": "string"}},
        "required": ["number", "note"], "additionalProperties": False}}},
    "required": ["handoffs"], "additionalProperties": False,
}
MAX_HANDOFF_CANDIDATES = 48


def handoff_candidates(clips: list[dict]) -> list[tuple[dict, float]]:
    """Moments worth asking about: in each stage clip, the best frame with two or more people in it, or else its
    opening second (a performer's clip usually starts as they're brought on). Two-person moments come first."""
    two, opening = [], []
    for c in clips:
        if c.get("kind", "stage") != "stage" or not c.get("rows"):
            continue
        many = [r for r in c["rows"] if r.get("faces", 0) >= 2]
        if many:
            two.append((c, max(many, key=lambda r: r["score"])["t"]))
        else:
            opening.append((c, min(0.6, c["duration"] / 2)))
    return (two + opening)[:MAX_HANDOFF_CANDIDATES]


def handoffs_with_llm(pages, k: int, model: str | None = None) -> list[dict]:
    import base64
    import io

    import anthropic

    from .select import DEFAULT_MODEL

    content = []
    for sheet in pages:
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(buf.getvalue()).decode()}})
    content.append({"type": "text", "text": HANDOFF_PROMPT + f"\n\nThere are {k} tiles."})
    msg = anthropic.Anthropic().messages.create(
        model=model or DEFAULT_MODEL, max_tokens=4000,
        output_config={"format": {"type": "json_schema", "schema": HANDOFF_SCHEMA}},
        messages=[{"role": "user", "content": content}])
    raw = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
    return json.loads(raw)["handoffs"]


def mark_handoffs(cands: list[tuple[dict, float]], found: list[dict]) -> int:
    """Record Claude's confirmed hand-offs on their clips (the moment, and what it shows). Returns how many."""
    n = 0
    for h in found:
        try:
            i = int(h["number"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < len(cands) and cands[i][0].get("handoff_t") is None:
            c, t = cands[i]
            c["handoff_t"] = t
            c["handoff_note"] = str(h.get("note", ""))
            n += 1
    return n


def place_handoffs(kinds: list[str], available: int, most: int = MAX_HANDOFFS) -> list[str]:
    """Turn a few stage slots into hand-off slots, spread through the edit: about one every dozen shots, at most
    `most`, never the first or last shot and never right after another hand-off."""
    kinds = list(kinds)
    n = min(available, most, max(1, round(len(kinds) / 12))) if available and most else 0
    taken = []
    for j in range(n):
        want = round((j + 1) * len(kinds) / (n + 1))
        options = [i for i in range(1, len(kinds) - 1) if kinds[i] == "stage" and all(abs(i - t) > 2 for t in taken)]
        if not options:
            break
        i = min(options, key=lambda i: abs(i - want))
        kinds[i] = "handoff"
        taken.append(i)
    return kinds


# ---- the edit ----------------------------------------------------------------------------------------------------

def slot_kinds(n: int, has_room: bool, has_crowd: bool, rooms: int = 1, crowd_every: int = CROWD_EVERY,
               end_on: str = "crowd", rng=None) -> list[str]:
    """What each shot should be: the room first (`rooms` shots) if there are room shots, crowd reactions among the
    stage shots, and how it ends (the crowd by default; the style can say stage or room).

    Reactions come about every `crowd_every` stage shots but never in a fixed rhythm: with a seed, each gap is drawn
    a little shorter or longer, so the edit doesn't settle into comic, crowd, comic, crowd. There are always at
    least two stage shots between reactions."""
    every = max(2, crowd_every) if crowd_every else 0

    def next_gap():
        if rng is None:
            return every
        # from a bit over half to one and a half times the average gap: the rhythm never settles, but the crowd
        # never disappears for long stretches either
        return int(rng.integers(max(2, round(every * 0.6)), max(round(every * 1.5), every + 2) + 1))

    kinds, run = [], 0
    gap = next_gap() if every else 0
    for i in range(n):
        if i < rooms and has_room:
            kinds.append("room")
        elif i == n - 1:
            kinds.append("crowd" if end_on == "crowd" and has_crowd else
                         "room" if end_on == "room" and has_room else "stage")
        elif has_crowd and every and run >= gap and i < n - 3:
            kinds.append("crowd")
            run, gap = 0, next_gap()
        else:
            kinds.append("stage")
            run += 1
    return kinds


def limit_crowd(kinds: list[str], available: int) -> list[str]:
    """Only as many crowd slots as there are good crowd laughs (each laugh is used once). The ones kept are spread
    evenly and always include the closing laugh; the rest become stage shots."""
    kinds = list(kinds)
    crowd = [i for i, k in enumerate(kinds) if k == "crowd"]
    if len(crowd) <= available:
        return kinds
    keep = set()
    if available:
        keep.add(crowd[-1])
        rest = crowd[:-1]
        for j in range(available - 1):
            keep.add(rest[round((j + 0.5) * len(rest) / (available - 1) - 0.5)])
    for i in crowd:
        if i not in keep:
            kinds[i] = "stage"
    return kinds


def sequence(clips: list[dict], slots: list[tuple[float, float]], kinds: list[str] | None = None,
             rng=None, style: dict | None = None) -> list[dict]:
    """Choose a clip for every slot. Each clip is used once (until clips run out); a person can come back but not
    within REPEAT_GAP shots, and less-used people come first; more energy, action and sharpness win; the closing
    shot is chosen first so the best one is saved for it."""
    usable = [c for c in clips if c.get("kind", "stage") != "other"] or list(clips)
    has = {k: any(c.get("kind", "stage") == k for c in usable) for k in ("room", "crowd")}
    rooms = 2 if sum(c.get("kind") == "room" for c in usable) >= 2 and len(slots) > 8 else 1
    st = style or {}
    kinds = list(kinds or slot_kinds(len(slots), has["room"] and st.get("open_room", True), has["crowd"], rooms,
                                     st.get("crowd_every", CROWD_EVERY), st.get("end_on", "crowd"), rng))
    kinds = limit_crowd(kinds, sum(c.get("kind") == "crowd" for c in usable))
    used_ranges, uses = {}, {}

    def mode_for(c, idx):
        kind = c.get("kind", "stage")
        if kinds[idx] == "handoff" and c.get("handoff_t") is not None:
            return "handoff"
        if kind == "stage" and idx + 1 < len(kinds) and kinds[idx + 1] == "crowd":
            return "punch"
        return kind

    def value(c, need, reuse, idx):
        mode = mode_for(c, idx)
        if c["name"] in used_ranges:
            if not reuse or c.get("kind") == "crowd":   # a laugh shown twice reads as the same people twice
                return None
            w = best_window(c["rows"], c["duration"], need, used_ranges[c["name"]], mode,
                            c.get("handoff_t") if mode == "handoff" else c.get("seen_t"))
            penalty = 3.0 * len(used_ranges[c["name"]])
        else:
            key = (round(need, 2), mode)
            if key not in c["windows"]:
                c["windows"][key] = best_window(c["rows"], c["duration"], need, (), mode,
                                                c.get("handoff_t") if mode == "handoff" else c.get("seen_t"))
            w, penalty = c["windows"][key], 0.0
        if w is None:
            return None
        full = 0.3 * c.get("full", 3) if c.get("kind") in ("crowd", "room") else 0.0
        if c.get("performer"):
            penalty += PERFORMER_PENALTY   # a performer in the seats: only when there's nothing better
        if c.get("kind") == "crowd" and uses.get(c.get("person") or c["name"], 0):
            penalty += GUEST_REPEAT_PENALTY   # the same guests again: only when there's nothing better
        noise = rng.normal(0, VARIETY) if rng is not None else 0.0
        return w, (0.6 * c.get("energy", 3) + w[1] + full - REUSE_PENALTY * uses.get(c.get("person") or c["name"], 0)
                   - penalty + noise)

    def clash(c, idx):
        """True if putting c here shows someone too soon: the same person within REPEAT_GAP shots, or a performer
        who also sits in a crowd shot within PERFORMER_GAP shots of their stage shot."""
        who = c.get("person") or c["name"]
        perf = c.get("performer") or ""
        for j in range(max(0, idx - PERFORMER_GAP + 1), min(len(slots), idx + PERFORMER_GAP)):
            o = chosen[j]
            if j == idx or not o:
                continue
            oc = o["clip"]
            o_who = oc.get("person") or oc["name"]
            if abs(j - idx) < REPEAT_GAP and o_who == who:
                return True
            if perf and oc.get("kind", "stage") == "stage" and o_who == perf:
                return True
            if oc.get("performer") and c.get("kind", "stage") == "stage" and oc["performer"] == who:
                return True
        return False


    # the closing shot first so the best is saved for it, then the shots that set up a reaction (they need a moment
    # that lands), then the reactions, then everything else in order
    n = len(slots)
    setups = [i for i in range(n - 1) if kinds[i] != "crowd" and kinds[i + 1] == "crowd"]
    reactions = [i for i in range(n - 1) if kinds[i] == "crowd"]
    order = [n - 1] + setups + reactions + [i for i in range(n - 1) if i not in setups and i not in reactions]
    chosen = [None] * len(slots)
    for idx in order:
        a, b = slots[idx]
        need = b - a
        best = None
        # keep the repeat gap if at all possible; within that, fresh clips before a new stretch of a used clip, and
        # the kind this slot wants before any kind
        for strict in (True, False):
            for reuse in (False, True):
                for want_kind in (kinds[idx], None):
                    for c in usable:
                        if want_kind == "handoff":
                            if c.get("handoff_t") is None:
                                continue
                        elif want_kind and c.get("kind", "stage") != want_kind:
                            continue
                        if strict and clash(c, idx):
                            continue
                        v = value(c, need, reuse, idx)
                        if v and (best is None or v[1] > best[2]):
                            best = (c, v[0], v[1])
                    if best:
                        break
                if best:
                    break
            if best:
                break
        if not best:
            continue
        c, (t0, _), _ = best
        if kinds[idx] == "handoff" and c.get("handoff_t") is not None and t0 <= c["handoff_t"] <= t0 + need + 0.25:
            ch_kind = "handoff"
        else:
            ch_kind = None
        used_ranges.setdefault(c["name"], []).append((t0, t0 + need))
        who = c.get("person") or c["name"]
        uses[who] = uses.get(who, 0) + 1
        chosen[idx] = {"clip": c, "in": t0, "kind": ch_kind}

    if st.get("story_order"):
        chosen = story_order(chosen, slots, kinds)

    shots = []
    for idx, ch in enumerate(chosen):
        a, b = slots[idx]
        if ch is None:
            if shots:   # nothing fits: the shot before runs on (it may slow to a hold at the clip's end)
                shots[-1]["song_end"] = round(b, 3)
                shots[-1]["duration"] = round(b - shots[-1]["song_start"], 3)
                shots[-1]["out"] = round(shots[-1]["in"] + shots[-1]["duration"], 3)
            continue
        c = ch["clip"]
        near = [r for r in c.get("rows", []) if ch["in"] - 0.25 <= r["t"] <= ch["in"] + (b - a) + 0.25]
        talk = round(float(np.mean([r.get("speech", 0.0) for r in near])), 2) if near else None
        laugh_after = max((r.get("laugh", 0.0) for r in c.get("rows", [])
                           if ch["in"] + (b - a) - 0.5 <= r["t"] <= ch["in"] + (b - a) + 1.0), default=0.0)
        shots.append({"talking": talk, "laugh_at_end": round(float(laugh_after), 2),
                      "slot": idx, "song_start": round(a, 3), "song_end": round(b, 3), "duration": round(b - a, 3),
                      "clip": c["name"], "video": c["video"], "in": ch["in"], "out": round(ch["in"] + b - a, 3),
                      "kind": ch.get("kind") or c.get("kind", "stage"), "person": c.get("person", ""),
                      "energy": c.get("energy", 3),
                      "note": c.get("handoff_note", "") if ch.get("kind") == "handoff" else c.get("note", ""),
                      "cube": c.get("cube")})
    if shots and shots[0]["song_start"] > slots[0][0]:   # an empty opening slot: the first shot starts earlier
        shots[0]["song_start"] = round(slots[0][0], 3)
        shots[0]["duration"] = round(shots[0]["song_end"] - shots[0]["song_start"], 3)
        shots[0]["out"] = round(shots[0]["in"] + shots[0]["duration"], 3)
    return shots


def story_order(chosen: list, slots: list[tuple[float, float]], kinds: list[str]) -> list:
    """The same shots, put in the order they were filmed, so the edit follows the event (arrival, then the service,
    then the close). Each shot finds the best moment of its clip for its new length; if one no longer fits, the
    order the editor chose stays."""
    filled = [i for i, ch in enumerate(chosen) if ch]
    picks = sorted((chosen[i] for i in filled),
                   key=lambda ch: (ch["clip"].get("shot_at", 0.0), ch["clip"]["name"], ch["in"]))
    out = list(chosen)
    taken = {}
    for idx, ch in zip(filled, picks):
        c = ch["clip"]
        need = slots[idx][1] - slots[idx][0]
        mode = "handoff" if ch.get("kind") == "handoff" else c.get("kind", "stage")
        w = best_window(c["rows"], c["duration"], need, taken.get(c["name"], ()), mode,
                        c.get("handoff_t") if mode == "handoff" else c.get("seen_t"))
        if w is None:
            return chosen
        taken.setdefault(c["name"], []).append((w[0], w[0] + need))
        out[idx] = dict(ch, **{"in": w[0]})
    return out


def roll_call(clips: list[dict], start: float, end: float, frames: int = FLASH_FRAMES) -> list[dict]:
    """The lineup flash: one face per comic, a couple of frames each, in show order (clip names follow the camera's
    order), filling start to end. When there are more comics than fit, the liveliest ones make it."""
    stage = [c for c in clips if c.get("kind", "stage") == "stage" and c.get("rows")]
    best = {}
    for c in stage:
        who = c.get("person") or c["name"]
        top = max(c["rows"], key=lambda r: r["score"])
        v = 0.6 * c.get("energy", 3) + top["score"]
        if who not in best or v > best[who][0]:
            best[who] = (v, c, top["t"])
    fits = max(1, int(round((end - start) * FPS)) // frames)
    picks = sorted(best.values(), key=lambda x: -x[0])[:fits]
    picks.sort(key=lambda x: x[1]["name"])
    if not picks:
        return []
    step = (end - start) / len(picks)
    out = []
    for i, (_, c, t) in enumerate(picks):
        a, b = start + i * step, (end if i == len(picks) - 1 else start + (i + 1) * step)
        t0 = max(min(t, c["duration"] - (b - a) - 0.05), 0.0)
        out.append({"slot": -1, "song_start": round(a, 4), "song_end": round(b, 4), "duration": round(b - a, 4),
                    "clip": c["name"], "video": c["video"], "in": round(t0, 3), "out": round(t0 + b - a, 3),
                    "kind": "roll call", "person": c.get("person", ""), "energy": c.get("energy", 3),
                    "note": "lineup flash", "cube": c.get("cube")})
    return out


def shot_size(c: dict) -> float:
    """How tight a clip is framed: the typical height of the main face as a share of the frame (a wide shot is small,
    a close-up large). 0 when no face was found."""
    faces = [r.get("face_h", 0.0) for r in c.get("rows", []) if r.get("face")]
    return float(np.median(faces)) if faces else 0.0


def angle_runs(shots: list[dict], clips: list[dict], rng=None, longest: int = 3) -> list[dict]:
    """The same moment from two or three framings back to back, the way an editor covers a beat with the wide, the
    medium and the close: after a stage shot (or a hand-off), the next stage slot or two can go to the clip the
    camera rolled just before or after it, on the same person (after a hand-off, on whoever was brought on), framed
    noticeably wider or tighter. Prefers working in (wide to close). Each clip is still used once."""
    order = {c["name"]: i for i, c in enumerate(sorted(clips, key=lambda c: c["name"]))}
    by_name = {c["name"]: c for c in clips}
    used = {s["clip"] for s in shots}
    out = [dict(s) for s in shots]
    i = 0
    while i < len(out) - 1:
        s = out[i]
        if s["kind"] not in ("stage", "handoff") or s["clip"] not in by_name:
            i += 1
            continue
        want = int(rng.choice([1, 2, 2, 3])) if rng is not None else 2
        want = min(want, longest)
        run, prev = 1, by_name[s["clip"]]
        while run < want and i + run < len(out) and out[i + run]["kind"] == "stage":
            slot = out[i + run]
            need = slot["song_end"] - slot["song_start"]
            size = shot_size(prev)
            best = None
            for c in clips:
                if c["name"] in used or c.get("kind", "stage") != "stage":
                    continue
                gap = abs(order[c["name"]] - order[prev["name"]])
                if gap == 0 or gap > 2:
                    continue
                if s["kind"] != "handoff" and (c.get("person") or c["name"]) != (prev.get("person") or prev["name"]):
                    continue
                other = shot_size(c)
                if size and other and 0.77 < other / size < 1.3:
                    continue    # the same framing: that's a repeat, not another angle
                w = best_window(c["rows"], c["duration"], need, (), "stage")
                if w is None:
                    continue
                value = w[1] - 0.5 * gap + (0.5 if other > size else 0.0)   # working in reads best
                if best is None or value > best[2]:
                    best = (c, w[0], value)
            if best is None:
                break
            c, t0, _ = best
            out[i + run] = dict(slot, clip=c["name"], video=c["video"], cube=c.get("cube"), **{"in": t0},
                                out=round(t0 + need, 3), kind="stage", person=c.get("person", ""),
                                energy=c.get("energy", 3), note=(c.get("note", "") + "; another angle").strip("; "))
            used.add(c["name"])
            prev = c
            run += 1
        i += run
    return out


def build_edit(clips: list[dict], song: dict, s0: float, drop: float, length: float, cut: str = "auto",
               flash: bool = True, rng=None, style: dict | None = None) -> list[dict]:
    """The whole edit, in song time from s0 for `length` seconds. With --cut auto and a lead-in before the drop:
    room shots, then the roll call ending on the drop, then shots cut on the drum hits. The fixed --cut modes cut on
    the beat grid instead."""
    end = s0 + length
    beats = song["beats"]
    beat_len = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.5
    if cut != "auto":
        slots = cut_grid(beats, s0, length, beats_per_shot(beat_len, cut))
        return sequence(clips, slots, rng=rng, style=style)
    st = style or {}
    flash = flash and st.get("flash", True)
    usable = [c for c in clips if c.get("kind", "stage") != "other"] or list(clips)
    has_room = any(c.get("kind") == "room" for c in usable) and st.get("open_room", True)
    has_crowd = any(c.get("kind") == "crowd" for c in usable)
    lead_slots, lead_kinds, flash_shots = [], [], []
    if drop - s0 >= 2 * beat_len:
        flash_start = drop
        if flash:
            before = [b for b in beats if b < drop - 1e-3][-FLASH_BEATS:]
            flash_start = before[0] if len(before) == FLASH_BEATS and before[0] > s0 + beat_len else drop
            flash_shots = roll_call(usable, flash_start, drop) if flash_start < drop else []
            if not flash_shots:
                flash_start = drop
        rooms = 2 if sum(c.get("kind") == "room" for c in usable) >= 2 and flash_start - s0 > 2.5 * beat_len else 1
        marks = [s0] + ([min((b for b in beats if s0 < b < flash_start), key=lambda b: abs(b - (s0 + flash_start) / 2))]
                        if rooms == 2 and any(s0 < b < flash_start for b in beats) else []) + [flash_start]
        lead_slots = list(zip(marks, marks[1:]))
        has_any_room = any(c.get("kind") == "room" for c in usable)
        lead_kinds = ["room" if has_any_room and st.get("open_room", True) else "stage"] * len(lead_slots)
        main_start = drop
    else:
        main_start = s0
    cuts = hit_cuts(song, main_start, end, rng=rng, style=st)
    marks = [main_start] + cuts + [end]
    main_slots = list(zip(marks, marks[1:]))
    main_kinds = slot_kinds(len(main_slots), has_room and not lead_slots, has_crowd, 1,
                            st.get("crowd_every", CROWD_EVERY), st.get("end_on", "crowd"), rng)
    main_kinds = place_handoffs(main_kinds, sum(c.get("handoff_t") is not None for c in usable),
                                int(st.get("handoffs", 0)))
    shots = sequence(clips, lead_slots + main_slots, lead_kinds + main_kinds, rng=rng, style=st)
    if st.get("angle_runs"):
        shots = angle_runs(shots, usable, rng)
    return sorted(shots + flash_shots, key=lambda x: x["song_start"])


def frame_counts(bounds: list[tuple[float, float]], origin: float, fps: float = FPS) -> list[int]:
    """Frames per shot, rounding each cut to the nearest frame from the start, so the cuts never drift off the beat
    however many shots there are."""
    marks = [round((a - origin) * fps) for a, _ in bounds] + [round((bounds[-1][1] - origin) * fps)]
    return [max(1, m2 - m1) for m1, m2 in zip(marks, marks[1:])]


def render(shots: list[dict], song_path: str, song_start: float, music_len: float, out: Path,
           end_card: str | None = None, work: Path | None = None) -> Path:
    """The vertical preview: each shot color converted and framed to 9:16, the end card after them, and the song
    under everything, fading out at the end."""
    work = Path(work or out.parent / "_work")
    seg_dir = work / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    counts = frame_counts([(s["song_start"], s["song_end"]) for s in shots], song_start)
    fill = (f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},setsar=1,"
            f"fps={FPS:.6f}")
    parts = []
    for i, (s, n) in enumerate(zip(shots, counts)):
        seg = seg_dir / f"{i:03d}.mp4"
        vf = (f"lut3d='{s['cube']}'," if s.get("cube") else "") + fill + ",tpad=stop_mode=clone:stop_duration=30"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{s['in']:.3f}", "-i", s["video"],
                        "-vf", vf, "-frames:v", str(n), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-r", f"{FPS:.6f}", str(seg)], check=True, stdin=subprocess.DEVNULL)
        parts.append(seg)
    card_len = 0.0
    if end_card:
        card_len = stills.duration(end_card)
        seg = seg_dir / "end_card.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", end_card, "-vf", fill, "-an",
                        "-frames:v", str(max(1, round(card_len * FPS))), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "16", "-pix_fmt", "yuv420p", "-r", f"{FPS:.6f}", str(seg)],
                       check=True, stdin=subprocess.DEVNULL)
        parts.append(seg)
    lst = work / "segments.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    total = (sum(counts) + (max(1, round(card_len * FPS)) if end_card else 0)) / FPS
    fade = min(1.5, total / 4)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-ss", f"{song_start:.3f}", "-i", song_path, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-af", f"afade=t=out:st={total - fade:.3f}:d={fade:.3f}", "-c:a", "aac", "-b:a", "256k",
                    "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)], check=True, stdin=subprocess.DEVNULL)
    return out


def video_fps(path: str) -> float:
    """A clip's frame rate. Newer ffprobe prints more than the rate here (a rotated phone or camera clip adds its
    display matrix, a timecode track adds a line), so the first real fraction is taken."""
    import re

    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    for a, b in re.findall(r"(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)", out):
        if float(a) > 0 and float(b) > 0:
            return float(a) / float(b)
    return FPS


def recorded_at(path: str) -> float:
    """When a clip was filmed (seconds since 1970): the camera's creation time, else the file's. For story order."""
    from datetime import datetime

    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time", "-of",
                          "default=nw=1:nk=1", str(path)], capture_output=True, text=True).stdout.strip()
    try:
        return datetime.fromisoformat(out.splitlines()[0].replace("Z", "+00:00")).timestamp()
    except (ValueError, IndexError):
        try:
            return os.stat(path).st_mtime
        except OSError:
            return 0.0


def resolve_plan(shots: list[dict], info: dict, name: str, cube: str | None = None) -> dict:
    """Everything the Resolve script needs, in frames: each shot's source in point and length, the song's start,
    the end card, and markers for the drop, every beat and the crowd reactions."""
    fps = FPS
    counts = frame_counts([(s["song_start"], s["song_end"]) for s in shots], info["song_start"], fps)
    rates = {}
    pieces = []
    for s, n in zip(shots, counts):
        f = rates.setdefault(s["video"], video_fps(s["video"]))
        pieces.append({"path": str(Path(s["video"]).resolve()), "src_in": int(round(s["in"] * f)), "frames": n,
                       "src_frames": max(1, int(round(n * f / fps))), "kind": s["kind"],
                       "label": f"{s['kind']}: {s['person'] or s['clip']}", "lut": bool(s.get("cube"))})
    card = info.get("end_card")
    card_frames = int(round(info.get("end_card_len", 0) * fps)) if card else 0
    total = sum(counts) + card_frames
    s0 = info["song_start"]
    markers = []
    if info.get("drop", s0) > s0:
        markers.append({"frame": int(round((info["drop"] - s0) * fps)), "color": "Red", "name": "drop",
                        "note": "the song's first drop: the roll call lands here"})
    for b in info.get("beats", []):
        f = int(round((b - s0) * fps))
        if 0 <= f < total and not any(abs(m["frame"] - f) < 2 for m in markers):
            markers.append({"frame": f, "color": "Blue", "name": "beat", "note": ""})
    at = 0
    for p, n in zip(pieces, counts):
        if p["kind"] == "crowd":
            markers.append({"frame": at, "color": "Green", "name": "crowd reaction", "note": p["label"]})
        elif p["kind"] == "handoff":
            markers.append({"frame": at, "color": "Yellow", "name": "host hand-off", "note": p["label"]})
        at += n
    song_fps = video_fps(info["song"])
    card_fps = video_fps(card) if card else fps
    return {"name": name, "fps": fps, "width": OUT_W, "height": OUT_H, "pieces": pieces,
            "song": str(Path(info["song"]).resolve()), "song_start": int(round(s0 * song_fps)), "song_fps": song_fps,
            "song_frames": total, "end_card": str(Path(card).resolve()) if card else None,
            "end_card_frames": card_frames,
            "end_card_src_frames": max(1, int(round(card_frames * card_fps / fps))) if card else 0,
            "lut": cube, "markers": sorted(markers, key=lambda m: m["frame"])}


RESOLVE_SCRIPT = r'''# roughcut recap: build the recap as a timeline in DaVinci Resolve, from the original clips.
# Workspace > Console > Py3, then:  exec(open("__PATH__").read())
import json

PLAN = json.loads(r"""__PLAN__""")


def get_resolve():
    for getter in (lambda: resolve, lambda: app.GetResolve()):
        try:
            return getter()
        except NameError:
            pass
    import DaVinciResolveScript as bmd
    return bmd.scriptapp("Resolve")


pm = get_resolve().GetProjectManager()
project = pm.GetCurrentProject() or pm.CreateProject("roughcut recap")
pool = project.GetMediaPool()
root = pool.GetRootFolder()
bin_ = next((f for f in root.GetSubFolderList() if f.GetName() == "roughcut recap"), None) \
    or pool.AddSubFolder(root, "roughcut recap")

known = {}
folders = [root]
while folders:
    fo = folders.pop()
    folders += fo.GetSubFolderList()
    for c in fo.GetClipList():
        known[c.GetClipProperty("File Path")] = c

wanted = {p["path"] for p in PLAN["pieces"]} | {PLAN["song"]}
if PLAN["end_card"]:
    wanted.add(PLAN["end_card"])
missing = sorted(p for p in wanted if p not in known)
if missing:
    pool.SetCurrentFolder(bin_)
    for item in pool.ImportMedia(missing) or []:
        known[item.GetClipProperty("File Path")] = item
lost = [p for p in wanted if p not in known]
if lost:
    raise SystemExit("roughcut: couldn't import " + ", ".join(lost) + ". Is the drive connected?")

name, k = PLAN["name"], 2
timeline = pool.CreateEmptyTimeline(name)
while timeline is None and k < 50:
    timeline = pool.CreateEmptyTimeline(f"{PLAN['name']} ({k})")
    k += 1
if timeline is None:
    raise SystemExit("roughcut: couldn't create a timeline")
project.SetCurrentTimeline(timeline)
timeline.SetSetting("useCustomSettings", "1")       # vertical, whatever the project is set to
timeline.SetSetting("timelineResolutionWidth", str(PLAN["width"]))
timeline.SetSetting("timelineResolutionHeight", str(PLAN["height"]))

start = timeline.GetStartFrame()
cursor, quirk, misses, luts = start, None, 0, 0
for p in PLAN["pieces"]:
    info = {"mediaPoolItem": known[p["path"]], "startFrame": p["src_in"],
            "endFrame": p["src_in"] + p["src_frames"] - 1 + (quirk or 0), "recordFrame": cursor,
            "trackIndex": 1, "mediaType": 1}
    placed = pool.AppendToTimeline([info])
    if placed and quirk is None:
        quirk = 1 if p["src_frames"] - placed[0].GetDuration() == 1 else 0
    if not placed:
        misses += 1
    elif PLAN["lut"] and p["lut"]:
        try:
            luts += bool(placed[0].SetLUT(1, PLAN["lut"]))
        except Exception:
            pass
    cursor += p["frames"]     # cuts stay on the planned frames (on the beat) whatever happened above

if PLAN["end_card"]:
    card = {"mediaPoolItem": known[PLAN["end_card"]], "startFrame": 0,
            "endFrame": PLAN["end_card_src_frames"] - 1 + (quirk or 0), "recordFrame": cursor,
            "trackIndex": 1, "mediaType": 1}
    if not pool.AppendToTimeline([card]):
        print("roughcut: couldn't place the end card")

song_len = int(round(PLAN["song_frames"] * PLAN["song_fps"] / PLAN["fps"]))
music = {"mediaPoolItem": known[PLAN["song"]], "startFrame": PLAN["song_start"],
         "endFrame": PLAN["song_start"] + song_len - 1, "recordFrame": start, "trackIndex": 1, "mediaType": 2}
if not pool.AppendToTimeline([music]):
    print("roughcut: couldn't place the song; put it on audio track 1 from "
          + format(PLAN["song_start"] / PLAN["song_fps"], ".2f") + "s into the file")

for m in PLAN["markers"]:
    timeline.AddMarker(m["frame"], m["color"], m["name"], m["note"], 1)

print(f"roughcut: built '{timeline.GetName()}': {len(PLAN['pieces']) - misses} shots"
      + (f" ({misses} FAILED to place)" if misses else "") + (", the end card" if PLAN["end_card"] else "")
      + f", the song, {len(PLAN['markers'])} markers"
      + (f"; the S-Log3 conversion LUT on {luts} shots" if PLAN["lut"] else ""))
print("roughcut: markers: Red = the drop, Blue = beats, Green = crowd reactions, Yellow = host hand-offs")
if PLAN["lut"] and not luts:
    print("roughcut: the LUT couldn't be applied by script; add " + PLAN["lut"] + " on node 1, or grade as usual")
'''


def write_resolve_script(shots: list[dict], info: dict, out: Path, cube: str | None = None,
                         name: str | None = None) -> Path:
    """The Resolve script that rebuilds the recap from the original clips, for finishing by hand."""
    path = Path(out) / "resolve_recap_timeline.py"
    lut = None
    if cube and Path(cube).exists():
        lut = str((Path(out) / "slog3_to_rec709.cube").resolve())
        Path(lut).write_bytes(Path(cube).read_bytes())
    plan = resolve_plan(shots, info, name or f"{Path(info['song']).stem[:30]} recap", lut)
    path.write_text(RESOLVE_SCRIPT.replace("__PLAN__", json.dumps(plan)).replace("__PATH__", str(path.resolve())))
    return path


def write_readme(out: Path, info: dict, shots: list[dict]) -> None:
    lines = [f"# Recap: {Path(info['song']).stem}", "",
             f"- Song section: {info['song_start']:.2f}s to {info['song_start'] + info['music_len']:.2f}s, "
             f"drop at {info['drop']:.2f}s ({info['tempo']:.0f} BPM, "
             + ("cut on the drum hits)" if info["cut"] == "auto" else f"cut every {info['cut']})"),
             f"- {len(shots)} shots from {info['clips_used']} of {info['clips_total']} clips"
             + (f", then the end card ({info['end_card_len']:.1f}s)" if info.get("end_card") else ""),
             f"- Labels by {info['tagged_by']}; talking and reactions heard by {info.get('audio_by', 'n/a')}; "
             f"seed {info.get('seed')} (use --seed {info.get('seed')} to repeat this edit)",
             f"- Style from {info.get('style', {}).get('from', 'defaults')}"
             + (f"; direction: {info['prompt']}" if info.get("prompt") else "")
             + (f"; notes: {info['style']['notes']}" if info.get("style", {}).get("notes") else ""), "", "| # | song | clip | in | length | kind | who | talking | reaction after | note |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(shots, 1):
        lines.append(f"| {i} | {s['song_start']:.2f} | {s['clip']} | {s['in']:.2f} | {s['duration']:.2f} | "
                     f"{s['kind']} | {s['person']} | {s.get('talking', '')} | {s.get('laugh_at_end', '')} | "
                     f"{s['note']} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")


def run(inputs, song: str, out: Path, length: float = 23.0, start: float | None = None, end_card: str | None = None,
        cut: str = "auto", log: str = "auto", exposure: float = 1.0, max_minutes: float = 5.0, use_llm: bool = True,
        model: str | None = None, workers: int | None = None, render_video: bool = True, section: str = "drop",
        flash: bool = True, use_panns: bool = True, seed: int | None = None, references=None,
        prompt: str = "", roll_call: bool = False, crowd_share: float | None = None) -> dict:
    import os
    from concurrent.futures import ThreadPoolExecutor

    out = Path(out)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    workers = workers or max(2, min(6, (os.cpu_count() or 4) // 2))
    song_path = str(song)
    skip = ({Path(song_path).resolve()} | ({Path(end_card).resolve()} if end_card else set())
            | {Path(r if isinstance(r, (str, Path)) else r[0]).resolve() for r in (references or [])})
    videos = [v for v in stills.find_videos(inputs, max_minutes) if Path(v).resolve() not in skip]
    if not videos:
        raise SystemExit("No clips to cut. Check the path (and --max-minutes).")

    print(f"Listening to {Path(song_path).name}")
    music = analyze(load_song(song_path))
    beat_len = float(np.median(np.diff(music["beats"]))) if len(music["beats"]) > 1 else 0.5
    card_len = stills.duration(end_card) if end_card else 0.0
    s0, drop = plan_section(music, length + card_len, start, section)
    where = f"the drop at {drop:.2f}s" if drop > s0 else f"{s0:.2f}s"
    print(f"  {music['tempo']:.0f} BPM; using {s0:.2f}s to {s0 + length:.2f}s (from {where})"
          f"{' plus ' + format(card_len, '.1f') + 's under the end card' if end_card else ''}; "
          + ("cutting on the drum hits" if cut == "auto" else f"a cut every {beats_per_shot(beat_len, cut)} beat(s)"))

    from . import reference
    if references or (prompt or "").strip():
        print(f"Reading {len(references or [])} reference(s)" + (" and your direction" if (prompt or "").strip() else ""))
    style = reference.build_style(references or [], prompt, use_llm, work, model)
    if roll_call:
        style["flash"] = True        # asked for on the command line: it wins over the brief
    if crowd_share is not None:
        share = min(max(float(crowd_share), 0.0), 0.6)
        style["crowd_every"] = 0 if share < 0.05 else max(1, int((1 - share) / share + 0.5))
    if not flash:
        style["flash"] = False
    if style["from"] != "defaults":
        print(f"  style: shots about {style['target']:.2f}s ({style['min_shot']:.2f} to {style['max_shot']:.2f}), cut on "
              f"{'the beat and snare' if style['on_hits'] else 'the beat'}, crowd about every {style['crowd_every']} "
              f"shot(s), {'a' if style['flash'] else 'no'} roll call, {style.get('handoffs', 0)} hand-off(s), "
              f"{'angle runs' if style.get('angle_runs') else 'single shots'}, ends on the {style['end_on']}"
              + (", in the order it was filmed" if style.get("story_order") else "")
              + (f"; favor {', '.join(style['favor'])}" if style["favor"] else ""))

    cube_path = None
    if log != "none":
        from .series.lut import write_cube
        cube_path = str(write_cube(work / f"slog3_{exposure:g}.cube", exposure=exposure))

    def look(v):
        if log == "slog3":
            cube = cube_path
        elif log == "none":
            cube = None
        else:
            d = stills.duration(v)
            cube = cube_path if stills.is_log([stills.grab(v, d * q, 480) for q in (0.2, 0.5, 0.8)]) else None
        rows = stills.cached_scan(v, cube, 0.5, work / "scan", exposure)
        return {"name": Path(v).name, "video": v, "cube": cube, "rows": rows, "duration": stills.duration(v),
                "shot_at": recorded_at(v), "windows": {}}

    print(f"Scoring {len(videos)} clip(s)")
    with ThreadPoolExecutor(workers) as ex:
        clips = list(ex.map(look, videos))

    from . import laughs
    panns = use_panns and laughs._panns_available()
    print(f"Listening to each clip for talking and laughter ({'PANNS' if panns else 'loudness only'})")
    for i, c in enumerate(clips, 1):
        audio = clip_audio(c["video"], work / "scan", panns)
        attach_audio(c["rows"], audio)
        c["audio_by"] = audio.get("by", "none")
        print(f"\r  {i}/{len(clips)}", end="", flush=True)
    print()

    # one frame per clip (its best moment) for the labels and the contact sheet
    def face_frame(c):
        # the clip's biggest laugh when it has one (so Claude can see whether the crowd is laughing), else its best frame
        top = (max(c["rows"], key=lambda r: r["score"] + 4.0 * r.get("laugh", 0.0)) if c["rows"]
               else {"t": c["duration"] / 2})
        c["best_t"] = top["t"]
        c["seen_t"] = top["t"]   # the moment Claude judges the clip by
        c["box"] = top.get("box")
        return stills.grab(c["video"], top["t"], 960, c["cube"])

    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(face_frame, clips))
    keep = [i for i, f in enumerate(frames) if f is not None]
    clips, frames = [clips[i] for i in keep], [frames[i] for i in keep]
    pages = [stills.contact_sheet(frames[i:i + stills.SHEET_TILES],
                                  range(i + 1, i + 1 + len(frames[i:i + stills.SHEET_TILES])),
                                  [c.get("box") for c in clips[i:i + stills.SHEET_TILES]])
             for i in range(0, len(clips), stills.SHEET_TILES)]
    for i, p in enumerate(pages, 1):
        p.save(work / f"clips_{i:02d}.jpg", quality=85)

    tagged_by = "score only (no Claude)"
    if use_llm:
        try:
            apply_tags(clips, tag_with_llm(pages, len(clips), model, style))
            tagged_by = "Claude"
            counts = {k: sum(c.get("kind") == k for c in clips) for k in ("stage", "crowd", "room", "other")}
            print("  Claude: " + ", ".join(f"{v} {k}" for k, v in counts.items() if v) + ", "
                  f"{len({c['person'] for c in clips if c.get('kind') == 'stage'})} different people on stage")
            dropped = sum("left out" in c.get("note", "") for c in clips)
            seated = sum(bool(c.get("performer")) for c in clips if c.get("kind") == "crowd")
            if dropped or seated:
                print(f"  {dropped} crowd clip(s) left out (nobody visibly engaged); {seated} with a performer in the "
                      "seats, used only if needed and kept far from their stage shots")
        except Exception as e:
            print(f"  Claude's labels unavailable ({str(e).splitlines()[0] if str(e) else type(e).__name__}); "
                  "every clip is a plain shot")

    if use_llm and tagged_by == "Claude" and style.get("handoffs", 0):
        cands = handoff_candidates(clips)
        if cands:
            frames_h = [stills.grab(c["video"], t, 960, c["cube"]) for c, t in cands]
            keep_h = [i for i, f in enumerate(frames_h) if f is not None]
            cands, frames_h = [cands[i] for i in keep_h], [frames_h[i] for i in keep_h]
            pages_h = [stills.contact_sheet(frames_h[i:i + stills.SHEET_TILES],
                                            range(i + 1, i + 1 + len(frames_h[i:i + stills.SHEET_TILES])))
                       for i in range(0, len(frames_h), stills.SHEET_TILES)]
            try:
                n = mark_handoffs(cands, handoffs_with_llm(pages_h, len(cands), model))
                print(f"  host hand-offs: {n} found among {len(cands)} moments with two people on stage or a "
                      "performer coming on")
            except Exception as e:
                print(f"  hand-off check unavailable ({str(e).splitlines()[0] if str(e) else type(e).__name__})")

    if seed is None:
        seed = int.from_bytes(os.urandom(2), "big")
    print(f"Editing (seed {seed}; run again with --seed {seed} for this exact edit, or without it for a new take)")
    shots = build_edit(clips, music, s0, drop, length, cut, flash, np.random.default_rng(seed), style)
    flashes = sum(s["kind"] == "roll call" for s in shots)
    print(f"Cut {len(shots)} shots from {len({s['clip'] for s in shots})} clips"
          + (f" (including a {flashes}-face roll call into the drop)" if flashes else ""))
    info = {"song": song_path, "song_start": round(s0, 3), "drop": round(drop, 3), "music_len": round(length, 3),
            "tempo": music["tempo"], "cut": cut, "end_card": end_card, "end_card_len": round(card_len, 3),
            "clips_total": len(clips), "clips_used": len({s["clip"] for s in shots}), "tagged_by": tagged_by,
            "beats": [b for b in music["beats"] if s0 - 1e-3 <= b <= s0 + length + card_len],
            "hits": [h for h in music["hits"] if s0 <= h[0] <= s0 + length]}
    info["audio_by"] = "PANNS" if panns else "loudness"
    info["seed"] = seed
    info["style"] = {k: v for k, v in style.items() if k != "prompt"}
    info["prompt"] = style.get("prompt", "")
    result = {"info": info, "shots": shots,
              "clips": [{k: c.get(k) for k in ("name", "kind", "person", "energy", "engaged", "performer", "full",
                                               "note", "best_t")} for c in clips]}
    (out / "recap.json").write_text(json.dumps(result, indent=1, default=str))
    write_readme(out, info, shots)
    if shots:
        script = write_resolve_script(shots, info, out, cube_path)
        print("Resolve timeline: in Workspace > Console (Py3), run")
        print(f'    exec(open("{script.resolve()}").read())')
    if render_video and shots:
        print("Rendering the preview")
        video = render(shots, song_path, s0, length, out / "recap.mp4", end_card, work)
        print(f"  {video}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roughcut recap", description="Cut event b-roll to the beat of a song.")
    ap.add_argument("inputs", nargs="+", help="clips, or folders of clips")
    ap.add_argument("--song", required=True, help="the song (an audio file, or a video: only its audio is used)")
    ap.add_argument("-o", "--out", help="output folder (default: <folder>_recap next to the footage)")
    ap.add_argument("--length", type=float, default=23.0, help="seconds of cut footage before the end card (default 23)")
    ap.add_argument("--start", type=stills_time, help="where in the song to start (seconds or M:SS); default: the "
                    "strongest stretch, chosen for you")
    ap.add_argument("--end-card", help="a video to put at the end, with the music running under it")
    ap.add_argument("--cut", choices=["auto", "beat", "2beats", "bar"], default="auto",
                    help="auto (default) cuts on the drum hits with varied shot lengths; beat, 2beats and bar cut on a "
                         "fixed beat grid")
    ap.add_argument("--section", choices=["drop", "loudest"], default="drop",
                    help="drop (default): open a bar before the song's first drop; loudest: the loudest stretch")
    ap.add_argument("--crowd-share", type=float, help="the share of shots that show the audience (0.2 to 0.35 is "
                    "typical); overrides the brief")
    ap.add_argument("--roll-call", action="store_true", help="always open with the roll call of performers into the "
                    "drop, whatever the references and brief suggest")
    ap.add_argument("--no-flash", action="store_true", help="never do the roll call")
    ap.add_argument("--reference", action="append", default=[], nargs="+", metavar=("VIDEO", "NOTE"),
                    help='a finished edit whose feel to follow, optionally with a note on what to take from it, e.g. '
                         '--reference last.mp4 "use its roll call and hand-offs, ignore its pace"; repeat for more')
    ap.add_argument("--prompt", default="", help='your direction in words, e.g. "worship night: the worship '
                    'leader, hands raised, a full room"')
    ap.add_argument("--seed", type=int, help="repeat an earlier edit exactly (each run prints its seed); by default "
                    "every run is a fresh take")
    ap.add_argument("--no-panns", action="store_true",
                    help="judge talking by loudness instead of the PANNS audio model (no laughter detection)")
    ap.add_argument("--log", choices=["auto", "slog3", "none"], default="auto", help="color: as in roughcut stills")
    ap.add_argument("--exposure", type=float, default=1.0, help="exposure for the S-Log3 conversion")
    ap.add_argument("--max-minutes", type=float, default=5.0, help="skip clips longer than this (default 5)")
    ap.add_argument("--no-llm", action="store_true", help="no Claude labels: every clip is a plain shot")
    ap.add_argument("--no-render", action="store_true", help="write the edit list only")
    a = ap.parse_args(argv)
    a.inputs = [x if Path(x).exists() or not Path(x.strip()).exists() else x.strip() for x in a.inputs]
    first = Path(a.inputs[0])
    folder = first if first.is_dir() else first.parent
    out = Path(a.out) if a.out else folder.parent / f"{folder.name}_recap"
    run(a.inputs, a.song.strip() if not Path(a.song).exists() else a.song, out, a.length, a.start, a.end_card,
        a.cut, a.log, a.exposure, a.max_minutes, not a.no_llm, render_video=not a.no_render, section=a.section,
        flash=not a.no_flash, use_panns=not a.no_panns, seed=a.seed,
        references=[[r[0].strip() if not Path(r[0]).exists() else r[0], *r[1:]] for r in a.reference], prompt=a.prompt,
        roll_call=a.roll_call, crowd_share=a.crowd_share)


def stills_time(value: str) -> float:
    secs = 0.0
    for part in value.strip().split(":"):
        secs = secs * 60 + float(part)
    return secs


if __name__ == "__main__":
    main()
