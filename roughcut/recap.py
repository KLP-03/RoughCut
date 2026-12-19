"""Recap mode: cut a folder of event b-roll to the beat of a song.

    roughcut recap CLIPS_FOLDER --song SONG [--length 23] [--end-card CARD] [--cut auto|beat|2beats|bar] [-o OUT]

What it does, in order:
1. Finds the beats and bars in the song, then picks the strongest stretch of it for the recap (or the one you name
   with --start), starting on the first beat of a bar. The music runs on under the end card and fades out.
2. Scores every clip the way the stills finder does (sharp faces, open eyes, exposure), about two frames a second,
   and converts Sony S-Log3 to normal color. Clips longer than --max-minutes (5) are skipped as full recordings.
3. Claude looks at one frame from each clip and labels it: who is in it (so one comic doesn't take over), whether it
   is the stage, the crowd or the room, and how much energy it has. Without Claude every clip is a plain shot.
4. Lays shots on the beat grid: an opening shot of the room if there is one, then comics with a crowd reaction every
   few shots, never the same person twice in a row, each clip used once, and the strongest stage shot last. Each shot
   uses the best-scoring stretch of its clip.
5. Renders a vertical preview (no dialogue, just the song) with the end card, and writes recap.json and README.md.

The source footage is only read.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import stills

OUT_W, OUT_H = 1080, 1920
FPS = 24000 / 1001
SHOT_SECONDS = 1.1          # target shot length for --cut auto; the nearest whole number of beats is used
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
    return {"tempo": float(np.atleast_1d(tempo)[0]), "beats": [round(float(b), 4) for b in beats],
            "downbeat_phase": downbeat_phase(strength), "rms_times": times, "rms": rms,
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

def best_window(rows: list[dict], clip_len: float, need: float, avoid=()) -> tuple[float, float] | None:
    """The start of the best-scoring stretch of `need` seconds in a clip (from its scan rows), and its mean score.
    `avoid` lists stretches already used. None if nothing fits."""
    lo, hi = EDGE, clip_len - EDGE - need
    if hi < lo:
        return None
    pts = sorted(rows, key=lambda r: r["t"])
    if not pts:
        return (lo, -99.0)
    best = None
    for start in np.arange(lo, hi + 1e-6, 0.25):
        if any(start < b + 0.5 and start + need > a - 0.5 for a, b in avoid):
            continue
        inside = [r["score"] for r in pts if start - 0.25 <= r["t"] <= start + need + 0.25]
        if not inside:
            continue
        s = float(np.mean(inside)) - 0.3 * float(np.std(inside))   # steady beats one great frame and a smear
        if best is None or s > best[1]:
            best = (round(float(start), 3), round(s, 3))
    if best is None and not avoid:
        return (lo, -99.0)
    return best


TAG_PROMPT = """You are editing a fast recap video of an event (a comedy show, a church service, a concert) cut to
music, with no dialogue. The {pages} contact sheet(s) show one frame from each of {k} clips, numbered 1 to {k}.
Each tile shows the whole frame with a close-up of the main face underneath (blank when no face was found).

For every clip give:
- kind: "stage" (a performer or speaker), "crowd" (the audience, reactions, laughing), "room" (the venue, the
  sign, a wide establishing shot with no clear subject) or "other" (unusable: blurred, dark, floor, a mistake)
- person: for stage clips, a short label for who it is (same person in the same clothes = the same label, across
  clips); for crowd clips, a label for the people in it; "" for room and other
- energy: 1 to 5, how lively the moment looks (big gestures, laughing, a packed room = high)
- note: a few words on what it shows"""

TAG_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"number": {"type": "integer"},
                       "kind": {"type": "string", "enum": ["stage", "crowd", "room", "other"]},
                       "person": {"type": "string"}, "energy": {"type": "integer"}, "note": {"type": "string"}},
        "required": ["number", "kind", "person", "energy", "note"], "additionalProperties": False}}},
    "required": ["clips"], "additionalProperties": False,
}


def tag_with_llm(pages, k: int, model: str | None = None) -> list[dict]:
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
    content.append({"type": "text", "text": TAG_PROMPT.format(k=k, pages=len(pages))})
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


# ---- the edit ----------------------------------------------------------------------------------------------------

def slot_kinds(n: int, has_room: bool, has_crowd: bool) -> list[str]:
    """What each shot should be: the room first if there is a room shot, a crowd reaction after every few stage
    shots, and a stage shot to finish."""
    kinds = []
    run = 0
    for i in range(n):
        if i == 0 and has_room:
            kinds.append("room")
        elif i == n - 1:
            kinds.append("stage")
        elif has_crowd and run >= CROWD_EVERY:
            kinds.append("crowd")
            run = 0
        else:
            kinds.append("stage")
            run += 1
    return kinds


def sequence(clips: list[dict], slots: list[tuple[float, float]]) -> list[dict]:
    """Choose a clip for every slot. Each clip is used once; one person never appears twice in a row and the least
    used people come first; higher energy and better scores win; the strongest stage shot is kept for last."""
    usable = [c for c in clips if c.get("kind", "stage") != "other"] or list(clips)
    has = {k: any(c.get("kind", "stage") == k for c in usable) for k in ("room", "crowd")}
    kinds = slot_kinds(len(slots), has["room"], has["crowd"])
    used_ranges, uses = {}, {}

    def value(c, need, reuse):
        if c["name"] in used_ranges:
            if not reuse:
                return None
            w = best_window(c["rows"], c["duration"], need, used_ranges[c["name"]])
            penalty = 3.0 * len(used_ranges[c["name"]])
        else:
            key = round(need, 2)
            if key not in c["windows"]:
                c["windows"][key] = best_window(c["rows"], c["duration"], need)
            w, penalty = c["windows"][key], 0.0
        if w is None:
            return None
        return w, 0.6 * c.get("energy", 3) + w[1] - 1.5 * uses.get(c.get("person") or c["name"], 0) - penalty

    # the closing shot first, so the best stage moment is saved for it
    order = [len(slots) - 1] + list(range(len(slots) - 1))
    chosen = [None] * len(slots)
    for idx in order:
        a, b = slots[idx]
        need = b - a
        prev = chosen[idx - 1] if idx > 0 else None
        nxt = chosen[idx + 1] if idx + 1 < len(slots) else None
        best = None
        # the kind this slot wants, then any kind; fresh clips first, then a new stretch of a used clip
        for reuse in (False, True):
            for want_kind in (kinds[idx], None):
                for strict in (True, False):
                    for c in usable:
                        if want_kind and c.get("kind", "stage") != want_kind:
                            continue
                        who = c.get("person") or c["name"]
                        if strict and any(o and (o["clip"].get("person") or o["clip"]["name"]) == who
                                          for o in (prev, nxt)):
                            continue
                        v = value(c, need, reuse)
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
        used_ranges.setdefault(c["name"], []).append((t0, t0 + need))
        who = c.get("person") or c["name"]
        uses[who] = uses.get(who, 0) + 1
        chosen[idx] = {"clip": c, "in": t0}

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
        shots.append({"slot": idx, "song_start": round(a, 3), "song_end": round(b, 3), "duration": round(b - a, 3),
                      "clip": c["name"], "video": c["video"], "in": ch["in"], "out": round(ch["in"] + b - a, 3),
                      "kind": c.get("kind", "stage"), "person": c.get("person", ""), "energy": c.get("energy", 3),
                      "note": c.get("note", ""), "cube": c.get("cube")})
    if shots and shots[0]["song_start"] > slots[0][0]:   # an empty opening slot: the first shot starts earlier
        shots[0]["song_start"] = round(slots[0][0], 3)
        shots[0]["duration"] = round(shots[0]["song_end"] - shots[0]["song_start"], 3)
        shots[0]["out"] = round(shots[0]["in"] + shots[0]["duration"], 3)
    return shots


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


def write_readme(out: Path, info: dict, shots: list[dict]) -> None:
    lines = [f"# Recap: {Path(info['song']).stem}", "",
             f"- Song section: {info['song_start']:.2f}s to {info['song_start'] + info['music_len']:.2f}s "
             f"({info['tempo']:.0f} BPM, cutting every {info['beats_per_shot']} beat(s))",
             f"- {len(shots)} shots from {info['clips_used']} of {info['clips_total']} clips"
             + (f", then the end card ({info['end_card_len']:.1f}s)" if info.get("end_card") else ""),
             f"- Labels by {info['tagged_by']}", "", "| # | song | clip | in | length | kind | who | note |",
             "|---|---|---|---|---|---|---|---|"]
    for i, s in enumerate(shots, 1):
        lines.append(f"| {i} | {s['song_start']:.2f} | {s['clip']} | {s['in']:.2f} | {s['duration']:.2f} | "
                     f"{s['kind']} | {s['person']} | {s['note']} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")


def run(inputs, song: str, out: Path, length: float = 23.0, start: float | None = None, end_card: str | None = None,
        cut: str = "auto", log: str = "auto", exposure: float = 1.0, max_minutes: float = 5.0, use_llm: bool = True,
        model: str | None = None, workers: int | None = None, render_video: bool = True) -> dict:
    import os
    from concurrent.futures import ThreadPoolExecutor

    out = Path(out)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    workers = workers or max(2, min(6, (os.cpu_count() or 4) // 2))
    song_path = str(song)
    skip = {Path(song_path).resolve()} | ({Path(end_card).resolve()} if end_card else set())
    videos = [v for v in stills.find_videos(inputs, max_minutes) if Path(v).resolve() not in skip]
    if not videos:
        raise SystemExit("No clips to cut. Check the path (and --max-minutes).")

    print(f"Listening to {Path(song_path).name}")
    music = analyze(load_song(song_path))
    beat_len = float(np.median(np.diff(music["beats"]))) if len(music["beats"]) > 1 else 0.5
    per_shot = beats_per_shot(beat_len, cut)
    card_len = stills.duration(end_card) if end_card else 0.0
    s0 = choose_section(music, length + card_len, start)
    slots = cut_grid(music["beats"], s0, length, per_shot)
    print(f"  {music['tempo']:.0f} BPM; using {s0:.2f}s to {s0 + length:.2f}s"
          f"{' (plus ' + format(card_len, '.1f') + 's under the end card)' if end_card else ''}; "
          f"{len(slots)} shots, a cut every {per_shot} beat(s)")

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
                "windows": {}}

    print(f"Scoring {len(videos)} clip(s)")
    with ThreadPoolExecutor(workers) as ex:
        clips = list(ex.map(look, videos))

    # one frame per clip (its best moment) for the labels and the contact sheet
    def face_frame(c):
        top = max(c["rows"], key=lambda r: r["score"]) if c["rows"] else {"t": c["duration"] / 2}
        c["best_t"] = top["t"]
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
            apply_tags(clips, tag_with_llm(pages, len(clips), model))
            tagged_by = "Claude"
            counts = {k: sum(c.get("kind") == k for c in clips) for k in ("stage", "crowd", "room", "other")}
            print("  Claude: " + ", ".join(f"{v} {k}" for k, v in counts.items() if v) + ", "
                  f"{len({c['person'] for c in clips if c.get('kind') == 'stage'})} different people on stage")
        except Exception as e:
            print(f"  Claude's labels unavailable ({str(e).splitlines()[0] if str(e) else type(e).__name__}); "
                  "every clip is a plain shot")

    shots = sequence(clips, slots)
    print(f"Cut {len(shots)} shots from {len({s['clip'] for s in shots})} clips")
    info = {"song": song_path, "song_start": round(s0, 3), "music_len": round(length, 3), "tempo": music["tempo"],
            "beats_per_shot": per_shot, "end_card": end_card, "end_card_len": round(card_len, 3),
            "clips_total": len(clips), "clips_used": len({s["clip"] for s in shots}), "tagged_by": tagged_by,
            "beats": [b for b in music["beats"] if s0 - 1e-3 <= b <= s0 + length + card_len]}
    result = {"info": info, "shots": shots,
              "clips": [{k: c.get(k) for k in ("name", "kind", "person", "energy", "note", "best_t")} for c in clips]}
    (out / "recap.json").write_text(json.dumps(result, indent=1, default=str))
    write_readme(out, info, shots)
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
                    help="how often to cut: every beat, every 2 beats, every bar, or auto (about 1 second)")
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
        a.cut, a.log, a.exposure, a.max_minutes, not a.no_llm, render_video=not a.no_render)


def stills_time(value: str) -> float:
    secs = 0.0
    for part in value.strip().split(":"):
        secs = secs * 60 + float(part)
    return secs


if __name__ == "__main__":
    main()
