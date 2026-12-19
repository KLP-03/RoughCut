"""Stills finder: pull the best photos out of event footage.

    roughcut stills FOLDER_OR_VIDEOS... [-o OUT] [-n 15] [--log auto|slog3|none] [--exposure 1.0] [--no-llm]

What it does, in order:
1. Looks at one frame per second of every clip (Sony S-Log3 footage is converted to normal color first; it is
   detected automatically, or set with --log).
2. Scores each frame the way a photographer culls: a sharp face first (judged inside the face, not across the whole
   frame, so a blurred background can't hide a soft face), open eyes, a reasonable size in frame, good exposure.
   Frames without a face (crowd, room, details) can still win if they are sharp.
3. Keeps the best moments, then searches the frames around each one (a second either side, 8 per second) for the
   sharpest face, since the best frame is rarely the one on the whole second.
4. Picks the final set: Claude looks at a contact sheet of the shortlist and chooses (eyes open, a good expression,
   no awkward mid-gesture frames, a mix of people). Without Claude, the scores decide, one photo per clip and no
   near-duplicates.
5. Saves each pick at full resolution as a high-quality JPEG, plus a contact sheet and stills.json.

The source footage is only read.
"""
import argparse
import base64
import io
import json
import math
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mxf", ".mkv", ".avi", ".mts"}
SAMPLE_LONG = 960      # long side of the frames used to scan a clip
REFINE_LONG = 1280     # long side of the frames used around a candidate moment
DETECT_LONG = 560      # long side of the small copy faces are found on


# ---- reading frames ----------------------------------------------------------------------------------------------

def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def _vf(long_side, cube, extra=None) -> list[str]:
    """Scale first, then convert color: converting a full 4K frame costs far more than a small one."""
    vf = [extra] if extra else []
    if long_side:
        vf.append(f"scale='if(gt(iw,ih),{long_side},-2)':'if(gt(iw,ih),-2,{long_side})'")
    if cube:
        vf.append(f"lut3d='{cube}'")
    return ["-vf", ",".join(vf)] if vf else []


def grab(path: str, t: float, long_side: int | None = None, cube: str | None = None):
    """One frame at t seconds as a BGR uint8 array (rotation from the camera applied), or None if it won't decode.
    A frame that takes more than 30 s to decode is skipped rather than holding up the whole run."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", path, "-frames:v", "1",
           *_vf(long_side, cube), "-f", "image2pipe", "-vcodec", "png", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=30).stdout
    except subprocess.TimeoutExpired:
        return None
    if not raw:
        return None
    import cv2

    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def frame_size(path: str, long_side: int) -> tuple[int, int]:
    """Width and height after scaling the long side to long_side, with the camera's rotation applied."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_side_data=rotation", "-of", "json", path],
                         capture_output=True, text=True).stdout
    st = (json.loads(out or "{}").get("streams") or [{}])[0]
    w, h = int(st.get("width", 1920)), int(st.get("height", 1080))
    rot = next((abs(int(d.get("rotation", 0))) for d in st.get("side_data_list", []) if "rotation" in d), 0)
    if rot in (90, 270):
        w, h = h, w
    if w >= h:
        return long_side, int(round(h * long_side / w / 2)) * 2
    return int(round(w * long_side / h / 2)) * 2, long_side


def keyframe_times(path: str) -> list[float]:
    """When each keyframe falls. Reading the file's index is quick: nothing is decoded."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time,flags", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
    times = []
    for line in out.splitlines():
        parts = line.split(",")
        if len(parts) >= 2 and "K" in parts[1]:
            try:
                times.append(float(parts[0]))
            except ValueError:
                pass
    return sorted(times)


def stream_frames(path: str, long_side: int, cube: str | None, start: float = 0.0, length: float | None = None,
                  fps: float | None = None, keyframes: bool = False):
    """Frames from one ffmpeg run, one at a time, so a long clip never sits in memory. Yields BGR arrays.
    keyframes=True decodes only the camera's keyframes, which is several times faster than every frame and,
    on cameras that place one every half second or so, still plenty for finding the good moments."""
    w, h = frame_size(path, long_side)
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if keyframes:
        cmd += ["-skip_frame", "nokey"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path]
    if length:
        cmd += ["-t", f"{length:.3f}"]
    cmd += [*_vf(long_side, cube, f"fps={fps}" if fps else None)]
    if keyframes:
        cmd += ["-fps_mode", "passthrough"] if _new_ffmpeg() else ["-vsync", "0"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    size = w * h * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


_FFMPEG_NEW = []


def _new_ffmpeg() -> bool:
    """ffmpeg 5 and later spell the frame-timing option -fps_mode; older builds only know -vsync."""
    if not _FFMPEG_NEW:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
        m = re.search(r"version n?(\d+)", out)
        _FFMPEG_NEW.append(bool(m) and int(m.group(1)) >= 5)
    return _FFMPEG_NEW[0]


def is_log(frames) -> bool:
    """Log footage (S-Log3 and similar) never reaches true black or full white: its darkest pixels sit well above 0
    and its brightest well below 255. Normal footage of a dark stage still has real blacks."""
    import cv2

    lows, highs = [], []
    for f in frames:
        if f is None:
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        lows.append(np.percentile(g, 1))
        highs.append(np.percentile(g, 99.5))
    if not lows:
        return False
    return float(np.median(lows)) >= 8 and float(np.median(highs)) <= 232


# ---- scoring -----------------------------------------------------------------------------------------------------

def _sharpness(gray) -> float:
    import cv2

    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else 0.0


def _eyes(gray_face) -> int:
    """Open eyes found in the top part of a face. The eye detector finds open eyes far more readily than closed
    ones, so this is a cheap blink check."""
    from .framing import _cascade

    h, w = gray_face.shape
    if h < 48:
        return 0
    top = gray_face[: int(h * 0.6)]
    eyes = _cascade("haarcascade_eye.xml").detectMultiScale(top, 1.1, 5, minSize=(max(8, w // 10),) * 2)
    return min(len(eyes), 2)


MIN_FACE = 0.06   # a face smaller than this share of the frame height is too small to make the photo about it


def find_faces(frame) -> list[tuple[int, int, int, int]]:
    """Face boxes (x, y, w, h), largest first. Like framing.detect_faces but tuned for speed on photos: it skips
    faces too small to matter and steps through sizes faster. Front faces first, then side profiles."""
    import cv2

    from .framing import MAX_FACE_Y, MIN_SKIN, _cascade, skin_share

    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    h, w = gray.shape
    size = (max(20, int(h * MIN_FACE)),) * 2
    found = list(_cascade("haarcascade_frontalface_default.xml").detectMultiScale(gray, 1.15, 6, minSize=size))
    if not found:
        prof = _cascade("haarcascade_profileface.xml")
        found = list(prof.detectMultiScale(gray, 1.15, 8, minSize=size))
        found += [(w - x - bw, y, bw, bh) for x, y, bw, bh in prof.detectMultiScale(cv2.flip(gray, 1), 1.15, 8, minSize=size)]
    keep = [tuple(int(v) for v in b) for b in found
            if (b[1] + b[3] / 2) / h <= MAX_FACE_Y and skin_share(frame, tuple(b)) >= MIN_SKIN]
    return sorted(keep, key=lambda b: -b[2] * b[3])


def score_frame(frame) -> dict:
    """How good a frame is as a photo. Returns the score and what went into it."""
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    th, tw = h // 6, w // 4
    tiles = [_sharpness(gray[y:y + th, x:x + tw]) for y in range(0, h - th + 1, th) for x in range(0, w - tw + 1, tw)]
    overall = float(np.percentile(tiles, 90))          # the sharpest part of the frame (the subject)
    mean = float(gray.mean())
    clipped = float((gray >= 250).mean())
    info = {"overall": round(overall, 1), "mean": round(mean, 1), "clipped": round(clipped, 4),
            "face": False, "face_sharp": 0.0, "eyes": 0, "face_h": 0.0}
    # Find faces on a small copy (much faster, and faces in event photos are never tiny), then judge
    # sharpness on the full-size frame.
    k = DETECT_LONG / max(h, w)
    faces = find_faces(cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame)
    info["faces"] = len(faces)   # two or more on stage can be a host handing off to a comic
    if faces:
        scale = 1 / k if k < 1 else 1
        x, y, bw, bh = (int(v * scale) for v in faces[0])
        fh = bh / h
        crop = gray[y:y + bh, x:x + bw]
        info.update(face=True, face_sharp=round(_sharpness(crop), 1), eyes=_eyes(crop), face_h=round(fh, 3),
                    box=[round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)])
        score = (math.log1p(info["face_sharp"]) + 0.6 * info["eyes"] + 0.3 * math.log1p(overall)
                 + 0.5 * min(fh / 0.12, 1.0))
    else:
        score = 0.8 * math.log1p(overall) - 0.5
    if mean < 30 or mean > 215:
        score -= 1.0                                   # too dark or washed out
    score -= min(clipped * 20, 1.5)                    # blown highlights (stage lights on skin)
    info["score"] = round(float(score), 3)
    return info


# ---- the pipeline ------------------------------------------------------------------------------------------------

def find_videos(inputs, max_minutes: float) -> list[str]:
    paths = []
    for p in map(Path, inputs):
        if p.is_dir():
            paths += sorted(str(v) for v in p.iterdir() if v.suffix.lower() in VIDEO_EXTS and not v.name.startswith("."))
        elif p.suffix.lower() in VIDEO_EXTS:
            paths.append(str(p))
    keep = []
    for v in paths:
        d = duration(v)
        if max_minutes and d > max_minutes * 60:
            print(f"  skipping {Path(v).name}: {d / 60:.0f} min is longer than --max-minutes {max_minutes:g} "
                  "(a full recording, not b-roll)")
            continue
        keep.append(v)
    return keep


def subject_motion(prev, cur, box) -> float:
    """How much the person moved between two sampled frames: the change inside the area around them minus the
    change in the rest of the frame, so a handheld wobble or a pan (everything moves) doesn't count as action."""
    import cv2

    if prev is None or prev.shape != cur.shape:
        return 0.0
    diff = cv2.absdiff(prev, cur)
    h, w = diff.shape
    if box:
        bx, by, bw, bh = box
        x0, y0, x1, y1 = body_box((bx * w, by * h, bw * w, bh * h), w, h)
    else:
        x0, y0, x1, y1 = w // 4, h // 6, 3 * w // 4, 5 * h // 6
    inside = diff[y0:y1, x0:x1]
    if inside.size == 0:
        return 0.0
    total = float(diff.sum())
    outside_n = diff.size - inside.size
    outside = (total - float(inside.sum())) / outside_n if outside_n else 0.0
    return round(max(float(inside.mean()) - outside, 0.0), 2)


def scan(video: str, cube: str | None, every: float = 1.0) -> list[dict]:
    """Score a frame about every `every` seconds through a clip. Uses the camera's keyframes when they come at
    least that often (fast), otherwise decodes the clip at that rate. Each row also says how much the person moved
    since the previous row ("move")."""
    import cv2

    d = duration(video)
    keys = keyframe_times(video)
    rows = []
    prev = [None]

    def add(f, t):
        r = dict(score_frame(f), t=round(t, 3))
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        r["move"] = subject_motion(prev[0], small, r.get("box"))
        prev[0] = small
        rows.append(r)

    keys = [t for t in keys if t >= 0]  # ffmpeg drops frames timed before the start (a trimmed copy has them)
    if keys and len(keys) >= max(2, 0.8 * d / every):
        last = -1e9
        for t, f in zip(keys, stream_frames(video, SAMPLE_LONG, cube, keyframes=True)):
            if t - last >= every * 0.95:
                add(f, t)
                last = t
    else:
        for i, f in enumerate(stream_frames(video, SAMPLE_LONG, cube, fps=1 / every)):
            add(f, i * every)
    return rows


SCAN_VERSION = 3   # bump when scoring changes, so old caches are ignored


def cached_scan(video: str, cube: str | None, every: float, cache_dir: Path, exposure: float = 1.0) -> list[dict]:
    """scan(), saved per clip in the output's _work/scan folder. A rerun into the same output folder (to change
    -n, or after a fix to the picking) skips straight to the picking. A changed clip or setting is scanned again."""
    st = os.stat(video)
    key = {"v": SCAN_VERSION, "size": st.st_size, "mtime": round(st.st_mtime), "every": every,
           "color": f"slog3 {exposure:g}" if cube else "as shot"}
    path = Path(cache_dir) / f"{Path(video).name}.json"
    try:
        saved = json.loads(path.read_text())
        if saved.get("key") == key:
            return saved["rows"]
    except (OSError, ValueError):
        pass
    rows = scan(video, cube, every)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"key": key, "rows": rows}))
    except OSError:
        pass
    return rows


def moments(rows: list[dict], per_clip: int, gap: float = 4.0) -> list[dict]:
    """The best few moments in a clip, at least `gap` seconds apart."""
    picked = []
    for r in sorted(rows, key=lambda r: -r["score"]):
        if all(abs(r["t"] - p["t"]) >= gap for p in picked):
            picked.append(r)
        if len(picked) == per_clip:
            break
    return picked


MOTION_WEIGHT = 0.6    # score lost for movement around the subject (a hand mid-swing blurs), on a log scale


def body_box(box, w, h):
    """The area a photo of this face is about: the face plus the hands and upper body around it."""
    x, y, bw, bh = box
    return (max(int(x - 1.5 * bw), 0), max(int(y - 0.5 * bh), 0),
            min(int(x + 2.5 * bw), w), min(int(y + 4 * bh), h))


def motion(prev, cur, nxt, box) -> float:
    """How much the subject is moving in this frame: the average change from the frames before and after, inside
    the body area. A still moment (the top of a gesture, a held pose) photographs sharp; a moving hand smears."""
    import cv2

    x0, y0, x1, y1 = box
    diffs = [float(cv2.absdiff(cur[y0:y1, x0:x1], o[y0:y1, x0:x1]).mean()) for o in (prev, nxt) if o is not None]
    return min(diffs) if diffs else 0.0


def refine(video: str, t: float, cube: str | None, span: float = 1.0, fps: float = 8.0) -> dict:
    """The best frame within `span` seconds of t: the sharpest face with the least movement around it. The best
    frame is rarely the one on the whole second. Decodes the window once, at `fps` frames a second."""
    import cv2

    start = max(t - span, 0.0)
    frames = list(stream_frames(video, REFINE_LONG, cube, start, 2 * span, fps))
    if not frames:
        return {"t": t, "score": -99}
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
             for f in frames]
    sh, sw = small[0].shape
    rows = []
    for i, f in enumerate(frames):
        r = dict(score_frame(f), t=round(start + i / fps, 3))
        if r.get("box"):
            bx, by, bw, bh = r["box"]
            box = body_box((bx * sw, by * sh, bw * sw, bh * sh), sw, sh)
        else:
            box = (0, 0, sw, sh)
        m = motion(small[i - 1] if i else None, small[i], small[i + 1] if i + 1 < len(small) else None, box)
        r["motion"] = round(m, 2)
        r["score"] = round(r["score"] - MOTION_WEIGHT * math.log1p(m), 3)
        rows.append(r)
    return max(rows, key=lambda r: r["score"])


def dhash(frame, size: int = 8) -> int:
    """A tiny fingerprint of a picture; two shots of the same moment have fingerprints a few bits apart."""
    import cv2

    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (size + 1, size))
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near_duplicate(a: int, b: int, bits: int = 10) -> bool:
    return bin(a ^ b).count("1") <= bits


def choose_by_score(cands: list[dict], n: int, per_clip: int = 1) -> list[dict]:
    """Best scores first, at most per_clip photos from one clip, and no near-duplicates. If that leaves fewer than
    n (only a few clips), a second pass allows more from the same clip, still without near-duplicates."""
    out, per = [], {}
    for limit in (per_clip, n):
        for c in sorted(cands, key=lambda c: -c["score"]):
            if len(out) == n:
                return out
            if c in out or per.get(c["clip"], 0) >= limit:
                continue
            if any(near_duplicate(c["hash"], o["hash"]) for o in out if "hash" in c and "hash" in o):
                continue
            out.append(c)
            per[c["clip"]] = per.get(c["clip"], 0) + 1
    return out


# ---- Claude's pick -----------------------------------------------------------------------------------------------

PICK_PROMPT = """You are a photo editor choosing photos from video frames of an event (a comedy show, a church
service, a concert or similar). The {pages} contact sheet(s) show {k} candidates, numbered 1 to {k} in each tile's
top-left corner. Each tile shows the whole frame with a close-up of the main face underneath.

Step 1, people: group every candidate by who is in it. The same person (same face, same clothes) is one group even
when the frames come from different moments. Give each group a short label ("fur hat, NO WORRIES top").

Step 2, picks: choose up to {n} photos to post, best first, at most one per person. Prefer:
- the face in focus, eyes open (a laugh with closed eyes is fine only when the face is sharp)
- a natural, flattering expression; avoid mid-word grimaces, mid-blink frames and awkward or exaggerated gestures
- strong composition: the subject clear of clutter, the venue's sign or backdrop in frame is a plus
- reject frames where the face is soft, in shadow or turned away, even if the scene looks good
Then, only if there are fewer than {n} people, list each person's next best frame after them, under "extras"."""

PICKS_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {"type": "array", "items": {
            "type": "object",
            "properties": {"label": {"type": "string"}, "numbers": {"type": "array", "items": {"type": "integer"}}},
            "required": ["label", "numbers"], "additionalProperties": False}},
        "picks": {"type": "array", "items": {
            "type": "object",
            "properties": {"number": {"type": "integer"}, "why": {"type": "string"}},
            "required": ["number", "why"], "additionalProperties": False}},
        "extras": {"type": "array", "items": {
            "type": "object",
            "properties": {"number": {"type": "integer"}, "why": {"type": "string"}},
            "required": ["number", "why"], "additionalProperties": False}},
    },
    "required": ["people", "picks", "extras"], "additionalProperties": False,
}
SHEET_TILES = 12   # candidates per contact sheet sent to Claude, so each face stays big enough to judge


def contact_sheet(frames, labels, boxes=None, cols: int = 6, tile_w: int = 240):
    """Frames in a grid with a number on each, as a PIL image. With face boxes (fractions of the frame), each
    tile also gets a close-up of the face underneath, so eyes and expression can be judged at a glance."""
    import cv2
    from PIL import Image, ImageDraw

    boxes = boxes or [None] * len(frames)
    tiles = []
    for f, box in zip(frames, boxes):
        h, w = f.shape[:2]
        thumb = cv2.resize(f, (tile_w, int(h * tile_w / w)), interpolation=cv2.INTER_AREA)
        if box:
            bx, by, bw, bh = box
            cx, cy, r = (bx + bw / 2) * w, (by + bh / 2) * h, max(bw * w, bh * h) * 0.9
            x0, y0 = int(max(cx - r, 0)), int(max(cy - r, 0))
            crop = f[y0:int(min(cy + r, h)), x0:int(min(cx + r, w))]
            face = cv2.resize(crop, (tile_w, tile_w), interpolation=cv2.INTER_AREA) if crop.size else None
        else:
            face = None
        if face is None:
            face = np.full((tile_w, tile_w, 3), 235, np.uint8)
        tiles.append(cv2.cvtColor(np.vstack([thumb, face]), cv2.COLOR_BGR2RGB))
    th = max(t.shape[0] for t in tiles) if tiles else tile_w
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * (tile_w + 6), rows * (th + 6)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (t, lab) in enumerate(zip(tiles, labels)):
        x, y = (i % cols) * (tile_w + 6), (i // cols) * (th + 6)
        sheet.paste(Image.fromarray(t), (x, y))
        draw.rectangle([x, y, x + 40, y + 22], fill="black")
        draw.text((x + 5, y + 4), str(lab), fill="yellow", font_size=16)
    return sheet


def pick_with_llm(sheets, k: int, n: int, model: str | None = None) -> dict:
    """Claude's choice from one or more contact sheets: {"people": [...], "picks": [...], "extras": [...]}."""
    import anthropic

    from .select import DEFAULT_MODEL

    content = []
    for sheet in sheets:
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(buf.getvalue()).decode()}})
    content.append({"type": "text", "text": PICK_PROMPT.format(k=k, n=n, pages=len(sheets))})
    msg = anthropic.Anthropic().messages.create(
        model=model or DEFAULT_MODEL, max_tokens=8000,
        output_config={"format": {"type": "json_schema", "schema": PICKS_SCHEMA}},
        messages=[{"role": "user", "content": content}])
    raw = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
    return json.loads(raw)


def apply_picks(short: list[dict], result: dict, n: int, per_clip: int = 1) -> list[dict]:
    """Turn Claude's answer into the final set, enforcing the rules in code rather than trusting the reply:
    one photo per person first (by Claude's grouping), never more than per_clip from one clip, then a second photo
    of someone only if there aren't enough people, then the best scores to fill any gap."""
    k = len(short)
    person = {}
    for g in result.get("people", []):
        for num in g.get("numbers", []):
            if isinstance(num, int) and 1 <= num <= k:
                person.setdefault(num - 1, g.get("label", ""))
    out, per_clip_n, people = [], {}, set()

    def take(i, why, by, repeat_ok):
        c = short[i]
        who = person.get(i, f"#{i}")   # ungrouped: counts as its own person
        if any(o is c for o, _, _ in out) or per_clip_n.get(c["clip"], 0) >= per_clip:
            return
        if who in people and not repeat_ok:
            return
        out.append((c, why, by))
        per_clip_n[c["clip"]] = per_clip_n.get(c["clip"], 0) + 1
        people.add(who)

    chosen = valid_picks(result.get("picks", []), k, k)
    extras = valid_picks(result.get("extras", []), k, k)

    def fill_from_scores(repeat_ok):
        rest = [c for c in short if not any(o is c for o, _, _ in out)
                and (repeat_ok or person.get(short.index(c), f"#{short.index(c)}") not in people)]
        for c in choose_by_score(rest, k, per_clip):
            if len(out) < n:
                take(short.index(c), "", "score", repeat_ok)

    for i, why in chosen + extras:          # 1. Claude's picks, one per person
        if len(out) < n:
            take(i, why, "claude", False)
    fill_from_scores(False)                 # 2. people Claude didn't pick, best score first
    for i, why in chosen + extras:          # 3. only then a second photo of someone, Claude's order
        if len(out) < n:
            take(i, why, "claude", True)
    fill_from_scores(True)                  # 4. anything left
    return [dict(c, why=why, picked_by=by, person=person.get(short.index(c), "")) for c, why, by in out[:n]]


def valid_picks(picks: list[dict], k: int, n: int) -> list[tuple[int, str]]:
    """Claude's numbers turned into 0-based indexes: in range, no repeats, at most n."""
    out, seen = [], set()
    for p in picks:
        try:
            i = int(p["number"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= i < k and i not in seen:
            seen.add(i)
            out.append((i, str(p.get("why", ""))))
        if len(out) == n:
            break
    return out


# ---- saving ------------------------------------------------------------------------------------------------------

def save_full(video: str, t: float, cube: str | None, dest: Path) -> tuple[int, int]:
    """The frame at full resolution, color converted, as a JPEG with full color detail (no chroma subsampling)."""
    from PIL import Image

    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1"]
    if cube:
        cmd += ["-vf", f"lut3d='{cube}'"]
    cmd += ["-pix_fmt", "rgb24", "-f", "image2pipe", "-vcodec", "png", "-"]
    raw = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    im.save(dest, "JPEG", quality=95, subsampling=0)
    return im.size


def stamp(t: float) -> str:
    return f"{int(t // 60):02d}m{t % 60:05.2f}s".replace(".", "-")


def run(inputs, out: Path, n: int = 15, log: str = "auto", exposure: float = 1.0, use_llm: bool = True,
        max_minutes: float = 20.0, per_clip: int = 1, every: float = 1.0, model: str | None = None,
        workers: int | None = None) -> list[dict]:
    out = Path(out)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    workers = workers or max(2, min(6, (os.cpu_count() or 4) // 2))  # each ffmpeg uses several cores itself
    videos = find_videos(inputs, max_minutes)
    if not videos:
        raise SystemExit("No videos to look through. Check the path (and --max-minutes).")
    print(f"Looking for {n} stills in {len(videos)} clip(s)")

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
            d = duration(v)
            cube = cube_path if is_log([grab(v, d * q, 480) for q in (0.2, 0.5, 0.8)]) else None
        rows = cached_scan(v, cube, every, work / "scan", exposure)
        return v, cube, rows, moments(rows, max(per_clip, 2))

    cands = []
    with ThreadPoolExecutor(workers) as ex:
        for k, (v, cube, rows, best) in enumerate(ex.map(look, videos), 1):
            name = Path(v).name
            times = ", ".join(f"{b['t']:.0f}s" for b in best)
            print(f"  [{k}/{len(videos)}] {name}: {len(rows)} frames, "
                  f"{'S-Log3 converted' if cube else 'normal color'}; best moments at {times}")
            cands += [dict(b, clip=name, video=v, cube=cube) for b in best]

    # Look closely around the strongest moments only: three times as many as we need.
    cands.sort(key=lambda c: -c["score"])
    short = []
    per = {}
    for c in cands:
        if per.get(c["clip"], 0) < per_clip + 1:
            short.append(c)
            per[c["clip"]] = per.get(c["clip"], 0) + 1
        if len(short) >= n * 3:
            break
    print(f"Checking the frames around {len(short)} moments")
    def close_look(c):
        c.update(refine(c["video"], c["t"], c["cube"]))
        f = grab(c["video"], c["t"], 960, c["cube"])
        c["hash"] = dhash(f) if f is not None else 0
        return f

    with ThreadPoolExecutor(workers) as ex:
        frames = list(ex.map(close_look, short))
    keep = [i for i, f in enumerate(frames) if f is not None]
    short, frames = [short[i] for i in keep], [frames[i] for i in keep]
    sheet = contact_sheet(frames, range(1, len(short) + 1), [c.get("box") for c in short]) if short else None
    if sheet:
        sheet.save(work / "shortlist.jpg", quality=85)

    picks = []
    if use_llm and short:
        try:
            pages = [contact_sheet(frames[i:i + SHEET_TILES], range(i + 1, i + 1 + len(frames[i:i + SHEET_TILES])),
                                   [c.get("box") for c in short[i:i + SHEET_TILES]])
                     for i in range(0, len(short), SHEET_TILES)]
            picks = apply_picks(short, pick_with_llm(pages, len(short), n, model), n, per_clip)
        except Exception as e:  # no sign-in, offline, or an odd reply: the scores still give a good set
            print(f"  Claude's pick unavailable ({str(e).splitlines()[0] if str(e) else type(e).__name__}); choosing by score")
            picks = []
    if not picks:
        picks = [dict(c, why="", picked_by="score") for c in choose_by_score(short, n, per_clip)]

    print(f"Saving {len(picks)} stills to {out}/")
    saved = []
    for i, p in enumerate(picks, 1):
        dest = out / f"{i:02d}_{Path(p['clip']).stem}_{stamp(p['t'])}.jpg"
        w, h = save_full(p["video"], p["t"], p["cube"], dest)
        saved.append({"file": dest.name, "clip": p["clip"], "time": p["t"], "size": [w, h], "score": p["score"],
                      "eyes": p.get("eyes", 0), "face": p.get("face", False), "color": "S-Log3 converted" if p["cube"] else "as shot",
                      "picked_by": p["picked_by"], "person": p.get("person", ""), "why": p.get("why", "")})
        print(f"  {dest.name} ({w}x{h})" + (f": {p['why']}" if p.get("why") else ""))
    finals = [(grab(p["video"], p["t"], 960, p["cube"]), p.get("box")) for p in picks]
    finals = [(f, b) for f, b in finals if f is not None]
    if finals:
        contact_sheet([f for f, _ in finals], range(1, len(finals) + 1), [b for _, b in finals],
                      cols=min(8, len(finals))).save(out / "contact_sheet.jpg", quality=88)
    (out / "stills.json").write_text(json.dumps({"stills": saved}, indent=1))
    return saved


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roughcut stills", description="Pull the best photos out of event footage.")
    ap.add_argument("inputs", nargs="+", help="video files or folders of videos")
    ap.add_argument("-o", "--out", help="output folder (default: <folder>_stills next to the footage)")
    ap.add_argument("-n", "--count", type=int, default=15, help="how many stills (default 15)")
    ap.add_argument("--log", choices=["auto", "slog3", "none"], default="auto",
                    help="color: auto-detect Sony S-Log3, force the S-Log3 conversion, or keep the color as shot")
    ap.add_argument("--exposure", type=float, default=1.0, help="exposure for the S-Log3 conversion (0.8 is darker)")
    ap.add_argument("--per-clip", type=int, default=1, help="most photos from one clip (default 1)")
    ap.add_argument("--max-minutes", type=float, default=20.0,
                    help="skip clips longer than this, like a full show recording (default 20; 0 keeps all)")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between frames scanned (default 1)")
    ap.add_argument("--no-llm", action="store_true", help="choose by score only, without Claude")
    a = ap.parse_args(argv)
    a.inputs = [x if Path(x).exists() or not Path(x.strip()).exists() else x.strip() for x in a.inputs]  # drag-in space
    first = Path(a.inputs[0])
    folder = first if first.is_dir() else first.parent
    out = Path(a.out) if a.out else folder.parent / f"{folder.name}_stills"
    run(a.inputs, out, a.count, a.log, a.exposure, not a.no_llm, a.max_minutes, a.per_clip, a.every)


if __name__ == "__main__":
    main()
