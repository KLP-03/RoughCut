"""Multicam mode: turn picked moments into edits that cut between the main camera and synced b-cam angles.

    roughcut multicam PICKS_FOLDER --bcam BCAM_FOLDER [--board BOARD_AUDIO] [-o OUT]

PICKS_FOLDER is a roughcut output folder with a clips.json (comedy mode's picks, or clips mode's), or a folder of
them (a whole batch). For each picked moment:

1. Sync. Every b-cam clip's audio is matched against the main recording (the sound of the room is in both), so
   roughcut knows exactly where each b-cam angle sits in the show. A clip shot between sets doesn't match anything
   and is left out.
2. Coverage. The b-cam angles that overlap the moment: the performer from the audience, or the audience itself.
   Claude labels each (stage, crowd, room) and says whether the faces in a crowd shot are engaged.
3. The cut. It opens on the main angle; stays on the performer through the setup and the line; cuts to the
   audience during each laugh, in after the laugh has started and out before it dies (the reaction is the real one,
   synced to that joke); comes back to the performer; and on longer stretches cuts to a b-cam angle of the
   performer at a pause between sentences, for variety. When no synced audience shot covers a laugh (b-cam clips
   are usually short and spread through the night), a reaction is borrowed from another audience shot, as editors
   do: picture only, the sound stays the real laugh. A borrowed shot never shows the comic who is on stage (Claude
   is shown the main angle to recognise them); shots from the same set's audience come first, shots showing another
   of the night's performers last, and no one reacts twice in one clip. The borrowed reaction is matched to the
   laugh: a big laugh gets someone laughing hard, a small one a grin (Claude's read of the shot, plus the laughter
   the b-cam itself heard). The same audience member isn't used in two picks in a row, and is used sparingly
   overall. --synced-only turns borrowing off.
4. Framing. Everything is vertical. The main angle is wide, so the comic can roam the stage: roughcut finds them
   four times a second and frames them like an operator, holding still while they stay near the middle and gliding
   to recentre when they walk. In Resolve each main-angle shot stays one clip, framed where the comic mostly is,
   with a purple marker on shots where they walk, ready for Smart Reframe: no reframe cuts.
5. Output. A vertical preview of every moment (main audio throughout, or the board with the room under it), and a
   Resolve script that builds each one as a timeline: roughcut's cut on V1, the main angle and every synced b-cam
   angle stacked below it (switched off) so you can re-cut by hand, the audio on A1, laugh markers.

The source footage is only read.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from . import recap, stills

SYNC_RATE = 8000
SYNC_HOP = 80                 # samples per feature frame: 100 frames a second
SYNC_Z = 8.0                  # a match this far above all other positions is clear...
SYNC_RATIO = 1.45             # ...as is one this much stronger than the next best spot
RESCUE_Z = 5.0                # a weaker match that fits exactly between its neighbours (see place_clips)
SYNC_VERSION = 3
MIN_OVERLAP = 1.0             # a b-cam clip must cover at least this much of a moment to be useful

OPEN_MAIN = 1.5               # the first seconds stay on the main angle (it sets up who and where)
CROWD_IN = 0.3                # arrive late: cut to the audience this long after the laugh starts
CROWD_OUT = 0.15              # leave early: back to the performer this long before the laugh ends
CROWD_MIN, CROWD_MAX = 0.6, 2.4
BCAM_AFTER = 6.0              # a b-cam angle of the performer once the main angle has run this long
BCAM_MIN, BCAM_MAX = 1.5, 4.0
MIN_SHOT = 0.8                # no main-angle sliver shorter than this between two cutaways
CHEAT_SAME_SET = 3.0          # a borrowed reaction from the same set's audience is preferred over another set's
CHEAT_PERFORMER = 10.0        # avoid borrowing a reaction shot that shows one of the night's performers
REUSE = 2.0                   # per earlier use of the same audience member, across all the picks
BACK_TO_BACK = 20.0           # the same audience member as in the pick before: only if there's nothing else
MATCH_WEIGHT = 8.0            # how much a borrowed reaction should match the size of the laugh it covers
SIZE_LEVEL = {"small": 0.25, "medium": 0.55, "big": 0.85}
ROOM_UNDER = 0.35             # with a board feed: the main camera's room sound under it...
ROOM_LAUGH = 0.85             # ...lifted during audience shots


# ---- sync ---------------------------------------------------------------------------------------------------------

def audio_features(path: str) -> np.ndarray:
    """A loudness pattern of the sound, a hundred values a second, flattened so that the same moment recorded by two
    cameras (one near the speaker, one in the room) looks alike: the slow level is removed, the rises and falls
    of speech and laughter remain."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar",
                          str(SYNC_RATE), "-f", "f32le", "-"], capture_output=True, stdin=subprocess.DEVNULL).stdout
    y = np.frombuffer(raw, np.float32)
    if len(y) < SYNC_HOP * 50:
        return np.zeros(0, np.float32)
    y = np.diff(y, prepend=0.0)                         # tilts toward speech, away from rumble
    n = len(y) // SYNC_HOP
    e = np.log(np.square(y[:n * SYNC_HOP]).reshape(n, SYNC_HOP).mean(1) + 1e-9)
    e = e - np.convolve(e, np.ones(50) / 50, mode="same")
    return ((e - e.mean()) / (e.std() + 1e-9)).astype(np.float32)


def best_offset(master: np.ndarray, clip: np.ndarray) -> tuple[float, float, float]:
    """Where clip sits inside master (seconds), and two measures of how clearly: z (the best match against all
    positions) and ratio (the best match against the best one at least a second away)."""
    if len(clip) == 0 or len(clip) > len(master):
        return 0.0, 0.0, 0.0
    n = 1 << int(np.ceil(np.log2(len(master) + len(clip))))
    corr = np.fft.irfft(np.fft.rfft(master, n) * np.conj(np.fft.rfft(clip, n)), n)[:len(master) - len(clip) + 1]
    i = int(np.argmax(corr))
    z = float((corr[i] - np.median(corr)) / (corr.std() + 1e-9))
    away = np.concatenate([corr[:max(0, i - 100)], corr[i + 100:]])
    ratio = float(corr[i] / away.max()) if len(away) and away.max() > 0 else 9.9
    return i * SYNC_HOP / SYNC_RATE, z, ratio


def confident(z: float, ratio: float) -> bool:
    return z >= SYNC_Z or ratio >= SYNC_RATIO


def match(master: np.ndarray, clip: np.ndarray) -> tuple[float, float, float]:
    """Where clip starts in master's time (seconds; negative when the clip started rolling first), and how clearly.
    Works both ways: a short b-cam clip inside a set, or a long b-cam roll with the whole set inside it."""
    if 0 < len(clip) <= len(master):
        return best_offset(master, clip)
    off, z, ratio = best_offset(clip, master)
    return -off, z, ratio


def place_clips(names: list[str], scores: dict[str, dict[str, tuple]], durations: dict[str, float],
                master_len: dict[str, float] | None = None) -> dict[str, dict]:
    """Decide where each clip goes. A clear match counts on its own. A weak one (a crowd shot far from the speakers,
    say) still counts when its best spot in a recording sits exactly in the gap between the clips recorded just
    before and just after it, in the same recording: cameras number their clips in order. A roll longer than a set
    (the b-cam left running) can hold several sets: every other set it clearly contains goes in "also"."""
    master_len = master_len or {}
    found = {}
    for n in names:
        best = max(scores[n].items(), key=lambda kv: kv[1][1], default=None)
        if best and confident(best[1][1], best[1][2]):
            found[n] = {"master": best[0], "offset": round(best[1][0], 3), "z": round(best[1][1], 1), "by": "sound"}
            also = {m: round(v[0], 3) for m, v in scores[n].items()
                    if m != best[0] and confident(v[1], v[2]) and durations[n] > master_len.get(m, float("inf"))}
            if also:
                found[n]["also"] = also
    order = sorted(names)
    for i, n in enumerate(order):
        if n in found:
            continue
        prev = next((found[m] | {"name": m} for m in reversed(order[:i]) if m in found), None)
        nxt = next((found[m] | {"name": m} for m in order[i + 1:] if m in found), None)
        if not prev or not nxt or prev["master"] != nxt["master"] or prev["master"] not in scores[n]:
            continue
        off, z, ratio = scores[n][prev["master"]]
        if z >= RESCUE_Z and prev["offset"] + durations[prev["name"]] - 1 <= off and off + durations[n] <= nxt["offset"] + 1:
            found[n] = {"master": prev["master"], "offset": round(off, 3), "z": round(z, 1), "by": "order"}
    return found


def sync(masters: dict[str, str], cams: list[str], cache: Path) -> dict[str, dict]:
    """Each b-cam clip's place: {clip name: {"master", "offset" (seconds into it), "z", "by", "path", "duration"}},
    only for clips that matched. Results are saved, so a rerun skips the listening."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "sync.json"

    def key(p):
        st = os.stat(p)
        return f"{Path(p).name}:{st.st_size}:{round(st.st_mtime)}"

    want = {"masters": sorted(key(p) for p in masters.values()), "cams": sorted(key(p) for p in cams),
            "version": SYNC_VERSION}
    try:
        saved = json.loads(path.read_text())
        if saved.get("key") == want:
            return saved["sync"]
    except (OSError, ValueError):
        pass
    feats = {name: audio_features(p) for name, p in masters.items()}
    by_name = {Path(p).name: str(p) for p in cams}
    scores, durations = {}, {}
    for n, p in by_name.items():
        f = audio_features(p)
        durations[n] = len(f) * SYNC_HOP / SYNC_RATE
        scores[n] = {m: match(mf, f) for m, mf in feats.items() if len(f) and len(mf)}
    found = place_clips(list(by_name), scores, durations,
                        {m: len(mf) * SYNC_HOP / SYNC_RATE for m, mf in feats.items()})
    for n, v in found.items():
        v.update(path=by_name[n], duration=round(durations[n], 3))
    path.write_text(json.dumps({"key": want, "sync": found}, indent=1))
    return found


def board_shifts(board: str, masters: dict[str, str]) -> dict[str, float]:
    """For each recording the board feed overlaps: board time = recording time + shift. Works whichever is longer
    (one board file for the whole night, or one per set)."""
    bf = audio_features(board)
    out = {}
    for k, src in masters.items():
        mf = audio_features(src)
        off, z, ratio = best_offset(bf, mf) if len(mf) <= len(bf) else best_offset(mf, bf)
        if confident(z, ratio):
            out[k] = off if len(mf) <= len(bf) else -off
    return out


# ---- the cut --------------------------------------------------------------------------------------------------------

def covering(start: float, end: float, master: str, synced: dict[str, dict]) -> list[dict]:
    """The synced b-cam clips that overlap [start, end] of the master, each with where the moment begins in it."""
    out = []
    for name, s in synced.items():
        offset = s["offset"] if s["master"] == master else s.get("also", {}).get(master)
        if offset is None:
            continue
        a, b = max(start, offset), min(end, offset + s["duration"])
        if b - a >= MIN_OVERLAP:
            out.append(dict(s, name=name, from_t=round(a - start, 3), to_t=round(b - start, 3),
                            shift=round(start - offset, 3)))         # cam time = moment time + shift
    return sorted(out, key=lambda c: c["from_t"])


def quality(cam: dict, a: float, b: float) -> float:
    """How usable a b-cam clip is over [a, b] of the moment: the mean of its scan scores there (sharp, exposed)."""
    rows = [r for r in cam.get("rows", []) if a + cam["shift"] - 0.25 <= r["t"] <= b + cam["shift"] + 0.25]
    return float(np.mean([r["score"] for r in rows])) if rows else 0.0


def who(c: dict) -> str:
    """Who is in a b-cam clip: Claude's label for the most visible person (the same label across clips), or the
    clip itself when there's no label."""
    return label_key(c.get("person")) or c["name"]


def joke_level(lg: dict) -> float:
    """How big a laugh is, 0 to 1, from comedy mode's size (judged against the rest of that set)."""
    return SIZE_LEVEL.get(lg.get("size"), 0.55)


def reaction_level(c: dict, cam_in: float, length: float) -> float:
    """How big the reaction in [cam_in, cam_in + length] of a b-cam clip looks and sounds, 0 to 1: Claude's energy
    for the shot (a grin is low, laughing hard is high), with the clip's own laughter there when it was heard."""
    energy = (min(5, max(1, c.get("energy", 3))) - 1) / 4
    rows = [r for r in c.get("rows", []) if cam_in - 0.25 <= r["t"] <= cam_in + length + 0.25]
    heard = [r["laugh"] for r in rows if "laugh" in r]
    if not heard or not c.get("heard"):
        return energy
    return 0.5 * energy + 0.5 * min(1.0, max(heard) / 0.6)


def cheat_windows(c: dict, length: float) -> list[float]:
    """Where a borrowed reaction of `length` seconds could come from in b-cam clip c: around the moment Claude saw
    (its most reactive frame), and around the loudest laugh the clip itself heard. Empty if the clip is too short."""
    if c["duration"] < length + 0.2:
        return []
    starts = [c.get("seen_t", c["duration"] / 2)]
    heard = [r for r in c.get("rows", []) if r.get("laugh", 0) > 0.3]
    if heard:
        starts.append(max(heard, key=lambda r: r["laugh"])["t"])
    return sorted({round(min(max(at - 0.4 * length, 0.1), c["duration"] - length - 0.1), 3) for at in starts})


def cheat_score(c: dict, cam_in: float, length: float, target: float, master: str | None, used: dict,
                avoid: set) -> float | None:
    """How good a borrowed reaction is for a laugh of size `target`, or None if the shot isn't usable there."""
    rows = [r for r in c.get("rows", []) if cam_in - 0.25 <= r["t"] <= cam_in + length + 0.25]
    q = float(np.mean([r["score"] for r in rows])) if rows else 0.0
    if q <= 0:
        return None
    return (0.1 * min(q, 30.0)
            - MATCH_WEIGHT * abs(reaction_level(c, cam_in, length) - target)
            + (CHEAT_SAME_SET if master and c.get("master") == master else 0.0)
            - (CHEAT_PERFORMER if c.get("performer") else 0.0)
            - REUSE * used.get(who(c), 0)
            - (BACK_TO_BACK if who(c) in avoid else 0.0))


def label_key(label) -> str:
    return " ".join(str(label or "").lower().split())


def borrowable(pool: list[dict], comic: str | None) -> list[dict]:
    """The audience shots that may be borrowed during a set. Never one showing the comic who is on stage in that
    set (they can't be in the audience and on stage at once). If Claude couldn't tell who that comic is, no shot that
    shows any of the night's performers is borrowed, to be safe."""
    comic = label_key(comic)
    if comic:
        return [c for c in pool if comic not in (label_key(c.get("performer")), label_key(c.get("person")))]
    return [c for c in pool if not c.get("performer")]


def plan_cut(duration: float, laughs: list[dict], pauses: list[float], cams: list[dict],
             pool: list[dict] | None = None, used: dict | None = None, master: str | None = None,
             avoid: set | None = None) -> list[dict]:
    """The edit of one moment, as back-to-back pieces {t0, t1, angle} in moment time, angle "main" or a b-cam clip
    name. Times of laughs and pauses are relative to the moment's start. cams are the b-cam clips synced over this
    moment. pool holds audience shots from anywhere: when no synced audience shot covers a laugh, a reaction is
    borrowed from the pool (picture only; the sound stays the real laugh), as editors do: one whose reaction is about
    as big as the laugh, from someone not seen in the pick before (avoid) and not seen often (used, by person, shared
    across the picks)."""
    crowd = [c for c in cams if c.get("kind") == "crowd" and c.get("engaged", True)]
    stage = [c for c in cams if c.get("kind", "stage") == "stage"]
    pool = [c for c in (pool or []) if c.get("kind") == "crowd" and c.get("engaged", True)]
    cuts = []                                           # (t0, t1, cam, cam_in or None when synced)
    used = {} if used is None else used
    avoid = avoid or set()
    here = set()                                        # people already in this moment: no one reacts twice

    def free(a, b):
        return all(b <= x0 or a >= x1 for x0, x1, *_ in cuts)

    # audience shots on the laughs: the real reaction, in late and out early
    for lg in sorted(laughs, key=lambda l: -l.get("score", 0)):
        a = lg["start"] + CROWD_IN
        b = min(lg["end"] - CROWD_OUT, a + CROWD_MAX)
        if duration - b < MIN_SHOT:
            b = duration                                # no sliver of the comic at the end: end on the laugh
        if b - a < CROWD_MIN or a < OPEN_MAIN or a > duration - CROWD_MIN or not free(a - MIN_SHOT, b + MIN_SHOT):
            continue
        options = [c for c in crowd if c["from_t"] <= a and c["to_t"] >= b and quality(c, a, b) > 0]
        if options:
            c = max(options, key=lambda c: quality(c, a, b) - REUSE * used.get(who(c), 0))
            cuts.append((round(a, 3), round(b, 3), c, None))
        else:
            best, best_q = None, None
            for c in pool:
                if who(c) in here:
                    continue
                for cam_in in cheat_windows(c, b - a):
                    q = cheat_score(c, cam_in, b - a, joke_level(lg), master, used, avoid)
                    if q is not None and (best_q is None or q > best_q):
                        best, best_q = (c, cam_in), q
            if not best:
                continue
            c = best[0]
            cuts.append((round(a, 3), round(b, 3), c, best[1]))
        used[who(c)] = used.get(who(c), 0) + 1
        here.add(who(c))

    # b-cam angles of the performer on longer stretches, from one pause between sentences to another
    for p in sorted(pauses):
        if p < OPEN_MAIN:
            continue
        main_from = max([x1 for x0, x1, *_ in cuts if x1 <= p] or [0.0])   # the main angle has run since here
        if p - main_from < BCAM_AFTER:
            continue
        for q in sorted((q for q in pauses if BCAM_MIN <= q - p <= BCAM_MAX), key=lambda q: abs((q - p) - 2.5)):
            if q > duration - 0.3 or not free(p - MIN_SHOT, q + MIN_SHOT):
                continue
            options = [c for c in stage if c["from_t"] <= p and c["to_t"] >= q and quality(c, p, q) > 0]
            if options:
                c = max(options, key=lambda c: quality(c, p, q) - REUSE * used.get(who(c), 0))
                cuts.append((round(p, 3), round(q, 3), c, None))
                used[who(c)] = used.get(who(c), 0) + 1
                here.add(who(c))
                break

    pieces, t = [], 0.0
    for a, b, c, cam_in in sorted(cuts, key=lambda x: x[0]):
        if a - t > 1e-3:
            pieces.append({"t0": round(t, 3), "t1": a, "angle": "main"})
        pieces.append({"t0": a, "t1": b, "angle": c["name"], "kind": c.get("kind", "stage"), "who": who(c),
                       "cam_in": round(a + c["shift"], 3) if cam_in is None else cam_in, "synced": cam_in is None})
        t = b
    if duration - t > 1e-3:
        pieces.append({"t0": round(t, 3), "t1": round(duration, 3), "angle": "main"})
    return pieces


# ---- following the comic across the stage ----------------------------------------------------------------------

TRACK_FPS = 4                 # looks a second at the main angle to find the comic
DEAD_ZONE = 0.22              # the comic may drift this far off centre (a share of the crop's width) before it moves
GLIDE = 0.8                   # a move to recentre takes this long, eased in and out like an operator's pan
MIN_HOLD = 1.0                # and the frame holds at least this long after a move


def track(source: str, start: float, end: float, cache: Path | None = None) -> list[tuple[float, float | None]]:
    """Where the comic stands across the main (wide) angle: (seconds from start, centre as a share of the frame
    width, or None when no one was found), TRACK_FPS times a second. A people detector finds the standing figures;
    the tallest one (the person on stage, not heads in the audience) near the last position wins."""
    import cv2

    key = f"{Path(source).name}_{start:.2f}_{end:.2f}.json"
    if cache:
        try:
            return [tuple(x) for x in json.loads((Path(cache) / key).read_text())]
        except (OSError, ValueError):
            pass
    w, h = 640, 360
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
                          "-i", source, "-vf", f"fps={TRACK_FPS},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-"], capture_output=True, stdin=subprocess.DEVNULL).stdout
    frames = np.frombuffer(raw, np.uint8)[:len(raw) // (w * h * 3) * w * h * 3].reshape(-1, h, w, 3)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    out, last = [], None
    for i, f in enumerate(frames):
        boxes, weights = hog.detectMultiScale(f, winStride=(8, 8), padding=(8, 8), scale=1.05)
        people = [((x + bw / 2) / w, bh / h, float(wt)) for (x, y, bw, bh), wt in zip(boxes, np.ravel(weights))
                  if bh >= 0.3 * h]
        if people:
            tallest = max(p[1] for p in people)
            people = [p for p in people if p[1] >= 0.7 * tallest]
            x = min(people, key=lambda p: abs(p[0] - last) if last is not None else -p[2])[0]
            last = x
            out.append((round(i / TRACK_FPS, 3), round(x, 4)))
        else:
            out.append((round(i / TRACK_FPS, 3), None))
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
        (Path(cache) / key).write_text(json.dumps(out))
    return out


def crop_share(src_w: int, src_h: int) -> float:
    """How much of the main angle's width a full-height 9:16 crop takes."""
    return min(1.0, src_h * 9 / 16 / src_w)


def camera_path(samples: list[tuple[float, float | None]], t0: float, t1: float, cw: float) -> list[tuple[float, float]]:
    """A virtual camera operator for one stretch of the main angle: keyframes (time, crop centre) that hold still
    while the comic stays near the middle and glide to recentre when they walk off it. Each stretch starts centred on
    the comic, since it follows a cut (the cut hides the reframe)."""
    near = [(t, x) for t, x in samples if t0 - 0.5 <= t <= t1 + 0.5]
    found = [x for _, x in near if x is not None]
    lo, hi = cw / 2, 1 - cw / 2

    def clamp(c):
        return round(min(max(c, lo), hi), 4)

    if not found:
        return [(t0, clamp(0.5)), (t1, clamp(0.5))]
    xs, prev = [], found[0]
    for _, x in near:                                    # gaps hold the last place the comic was seen
        prev = x if x is not None else prev
        xs.append(prev)
    xs = [float(np.median(xs[max(0, i - 2):i + 3])) for i in range(len(xs))]    # gestures aren't moves
    times = [t for t, _ in near]
    start_x = next((x for t, x in zip(times, xs) if t >= t0), xs[0])
    c = clamp(start_x)
    keys, busy = [(t0, c)], t0
    for t, x in zip(times, xs):
        if t < max(busy, t0) or t >= t1 - 0.3:
            continue
        if abs(x - c) > DEAD_ZONE * cw and abs(clamp(x) - c) > 0.01:
            end = min(t + GLIDE, t1)
            keys += [(round(t, 3), c), (round(end, 3), clamp(x))]
            c, busy = clamp(x), end + MIN_HOLD
    keys.append((t1, c))
    return keys


def path_at(keys: list[tuple[float, float]], t: float) -> float:
    for (ta, ca), (tb, cb) in zip(keys, keys[1:]):
        if t <= tb:
            u = 0.0 if tb <= ta else min(max((t - ta) / (tb - ta), 0.0), 1.0)
            return ca + (cb - ca) * (3 * u * u - 2 * u * u * u)
    return keys[-1][1]


def crop_x_expr(keys: list[tuple[float, float]], t0: float, src_w: int, cw_px: int) -> str:
    """An ffmpeg expression for the crop's left edge, in pixels, over a piece starting at t0 (moment time)."""
    def px(c):
        return int(round(min(max(c * src_w - cw_px / 2, 0), src_w - cw_px)))

    expr = str(px(keys[-1][1]))
    for (ta, ca), (tb, cb) in reversed(list(zip(keys, keys[1:]))):
        a, b = ta - t0, tb - t0
        if px(ca) == px(cb) or b <= a:
            seg = str(px(ca))
        else:
            u = f"((t-{a:.3f})/{b - a:.3f})"
            seg = f"{px(ca)}+{px(cb) - px(ca)}*(3*{u}*{u}-2*{u}*{u}*{u})"
        expr = f"if(lt(t,{b:.3f}),{seg},{expr})"
    return expr


def moves(keys: list[tuple[float, float]]) -> int:
    return sum(abs(cb - ca) > 1e-4 for (_, ca), (_, cb) in zip(keys, keys[1:]))


def resting_place(keys: list[tuple[float, float]]) -> float:
    """One still framing for a stretch in Resolve: where the camera path spends most of its time."""
    t0, t1 = keys[0][0], keys[-1][0]
    if t1 <= t0:
        return keys[0][1]
    return round(float(np.median([path_at(keys, t0 + (t1 - t0) * i / 50) for i in range(51)])), 4)


def main_framing(source: str, start: float, end: float) -> float:
    """Where to center the vertical crop of the main (landscape) angle for this moment: on the performer's face
    when one is found, else the middle. (A two-person stack isn't used here: the b-cam angles carry the variety.)"""
    from . import framing

    mode, cx, *_ = framing.classify_shot(source, start, end)
    return cx if mode == framing.FACE else 0.5


# ---- output ---------------------------------------------------------------------------------------------------------

def render_moment(pick: dict, source: str, src_w: int, src_h: int, pieces: list[dict], cams: dict[str, dict],
                  out: Path, work: Path, board: dict | None = None) -> Path:
    """The vertical preview of one moment: each piece cropped or color converted to 1080x1920, cuts on exact frames,
    the main recording's sound throughout (or the board with the room under it, lifted on audience shots)."""
    from . import framing

    work.mkdir(parents=True, exist_ok=True)
    counts = recap.frame_counts([(p["t0"], p["t1"]) for p in pieces], 0.0)
    cx = pick.get("main_cx", 0.5)
    parts = []
    for i, (p, n) in enumerate(zip(pieces, counts)):
        seg = work / f"{i:03d}.mp4"
        if p["angle"] == "main":
            cw = min(src_w, round(src_h * 9 / 16) // 2 * 2)
            keys = p.get("keys") or [(p["t0"], cx), (p["t1"], cx)]
            x = crop_x_expr(keys, p["t0"], src_w, cw)
            vf = f"crop={cw}:{src_h}:'{x}':0,scale={framing.OUT_W}:{framing.OUT_H}:flags=lanczos,setsar=1"
            src, t = source, pick["start"] + p["t0"]
        else:
            c = cams[p["angle"]]
            vf = (f"lut3d='{c['cube']}'," if c.get("cube") else "") + \
                 f"scale={framing.OUT_W}:{framing.OUT_H}:force_original_aspect_ratio=increase," \
                 f"crop={framing.OUT_W}:{framing.OUT_H},setsar=1"
            src, t = c["path"], p["cam_in"]
        vf += f",fps={recap.FPS:.6f},tpad=stop_mode=clone:stop_duration=5"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{max(t, 0):.3f}", "-i", src, "-vf", vf,
                        "-frames:v", str(n), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                        "-pix_fmt", "yuv420p", "-r", f"{recap.FPS:.6f}", str(seg)], check=True, stdin=subprocess.DEVNULL)
        parts.append(seg)
    lst = work / "pieces.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in parts))
    total = sum(counts) / recap.FPS
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
           "-ss", f"{pick['start']:.3f}", "-i", source]
    if board:
        crowd = [p for p in pieces if p.get("kind") == "crowd"]
        lift = "+".join(f"between(t,{p['t0']:.3f},{p['t1']:.3f})" for p in crowd) or "0"
        cmd += ["-ss", f"{pick['start'] + board['shift']:.3f}", "-i", board["path"], "-filter_complex",
                f"[1:a]volume='if({lift},{ROOM_LAUGH},{ROOM_UNDER})':eval=frame[room];"
                f"[2:a][room]amix=inputs=2:duration=first:normalize=0[a]", "-map", "0:v", "-map", "[a]"]
    else:
        cmd += ["-map", "0:v", "-map", "1:a"]
    cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-t", f"{total:.3f}", "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    return out


RESOLVE_SCRIPT = r'''# roughcut multicam: build each moment as a timeline: roughcut's cut on V1, every angle stacked below.
# Workspace > Console > Py3, then:  exec(open("__PATH__").read())
import json

BCAM_ROTATE = 0  # if the b-cam shots come out sideways, set this to 90 (or -90), delete the timelines and run again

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
project = pm.GetCurrentProject() or pm.CreateProject("roughcut multicam")
pool = project.GetMediaPool()
root = pool.GetRootFolder()


def subfolder(parent, name):
    return next((f for f in parent.GetSubFolderList() if f.GetName() == name), None) or pool.AddSubFolder(parent, name)


bin_ = subfolder(root, "roughcut multicam")
reactions_bin = subfolder(bin_, "Audience reactions")
known, where = {}, {}
folders = [root]
while folders:
    fo = folders.pop()
    folders += fo.GetSubFolderList()
    for c in fo.GetClipList():
        known[c.GetClipProperty("File Path")] = c
        where[c.GetClipProperty("File Path")] = fo.GetUniqueId()

# every audience shot with a visible reaction goes in its own folder, marked at the reaction, for swapping by hand
reaction_paths = [r["path"] for r in PLAN["reactions"]]
missing = [p for p in reaction_paths if p not in known]
if missing:
    pool.SetCurrentFolder(reactions_bin)
    for item in pool.ImportMedia(missing) or []:
        known[item.GetClipProperty("File Path")] = item
move = [known[p] for p in reaction_paths if p in known and where.get(p) == bin_.GetUniqueId()]
if move:
    pool.MoveClips(move, reactions_bin)   # from an earlier run, when they sat in the main bin
for r in PLAN["reactions"]:
    item = known.get(r["path"])
    if item is None:
        continue
    have = item.GetMarkers() or {}
    if r["frame"] not in have:
        item.AddMarker(r["frame"], "Yellow", f"reaction ({r['level']})", r["note"], 1)

wanted = sorted({PLAN["source"]} | {c["path"] for m in PLAN["moments"] for c in m["angles"] + m["pieces"]
                                     if c.get("path")} | ({PLAN["board"]} if PLAN.get("board") else set()))
missing = [p for p in wanted if p not in known]
if missing:
    pool.SetCurrentFolder(bin_)
    for item in pool.ImportMedia(missing) or []:
        known[item.GetClipProperty("File Path")] = item
lost = [p for p in wanted if p not in known]
if lost:
    raise SystemExit("roughcut: couldn't import " + ", ".join(lost) + ". Is the drive connected?")

END_FIX = None   # Resolve's endFrame is inclusive in some versions and exclusive in others: found on the first clip


def place(timeline, path, src_in, frames, rec, track, media_type=1):
    global END_FIX
    info = {"mediaPoolItem": known[path], "startFrame": src_in, "endFrame": src_in + frames - 1 + (END_FIX or 0),
            "recordFrame": rec, "trackIndex": track, "mediaType": media_type}
    got = pool.AppendToTimeline([info])
    if not got:
        return None
    if END_FIX is None:
        END_FIX = 1 if frames - got[0].GetDuration() == 1 else 0
        if END_FIX:
            print("roughcut: Resolve's endFrame excludes the last frame here; placing every clip one frame longer")
            timeline.DeleteClips(got)
            info["endFrame"] += 1
            got = pool.AppendToTimeline([info])
            if not got:
                return None
    return got[0]


def frame_main(item, spec):
    item.SetProperty("ZoomX", spec["zoom"])
    item.SetProperty("ZoomY", spec["zoom"])
    item.SetProperty("Pan", spec["pan"])


def frame_bcam(item, clip):
    item.SetProperty("ZoomX", clip["zoom"])
    item.SetProperty("ZoomY", clip["zoom"])
    if BCAM_ROTATE:
        item.SetProperty("RotationAngle", float(BCAM_ROTATE))
    if clip.get("lut") and PLAN.get("lut"):
        try:
            return bool(item.SetLUT(1, PLAN["lut"]))
        except Exception:
            pass
    return False


existing = set()
for i in range(1, project.GetTimelineCount() + 1):
    existing.add(project.GetTimelineByIndex(i).GetName())

for m in PLAN["moments"]:
    name, k = m["name"], 2
    while name in existing:
        name, k = f"{m['name']} ({k})", k + 1
    timeline = pool.CreateEmptyTimeline(name)
    if timeline is None:
        print("roughcut: couldn't create", name)
        continue
    existing.add(name)
    project.SetCurrentTimeline(timeline)
    timeline.SetSetting("useCustomSettings", "1")
    timeline.SetSetting("timelineResolutionWidth", "1080")
    timeline.SetSetting("timelineResolutionHeight", "1920")
    timeline.SetSetting("timelineInputResMismatchBehavior", "centerCrop")   # 1:1 pixels, so the numbers line up
    for rate in PLAN["rates"]:
        if timeline.SetSetting("timelineFrameRate", rate):
            break
    need = 2 + len(m["angles"])
    while timeline.GetTrackCount("video") < need:
        timeline.AddTrack("video")
    start = timeline.GetStartFrame()
    misses, short = 0, 0
    # V1: roughcut's cut, each shot at its planned frame
    for p in m["pieces"]:
        item = place(timeline, p["path"], p["src_in"], p["frames"], start + p["rec"], 1)
        if not item:
            misses += 1
            continue
        short += item.GetDuration() < p["frames"]
        if p["angle"] == "main":
            frame_main(item, p)
        else:
            frame_bcam(item, p)
    # V2: the main angle, whole; V3 and up: each synced b-cam angle where it covers the moment
    main = place(timeline, PLAN["source"], m["main_in"], m["frames"], start, 2)
    if main:
        frame_main(main, m)
    for k, a in enumerate(m["angles"], 3):
        item = place(timeline, a["path"], a["src_in"], a["frames"], start + a["rec"], k)
        if item:
            frame_bcam(item, a)
    for k in range(2, need + 1):
        try:
            timeline.SetTrackEnable("video", k, False)     # stacked for re-cutting, hidden from the output
        except Exception:
            pass
    # A1: the sound
    if PLAN.get("board"):
        place(timeline, PLAN["board"], m["board_in"], m["board_frames"], start, 1, 2)
        while timeline.GetTrackCount("audio") < 2:
            timeline.AddTrack("audio", "stereo")
        place(timeline, PLAN["source"], m["main_in"], m["frames"], start, 2, 2)
    else:
        place(timeline, PLAN["source"], m["main_in"], m["frames"], start, 1, 2)
    for mk in m["markers"]:
        timeline.AddMarker(mk["frame"], mk["color"], mk["name"], mk["note"], 1)
    placed = len(timeline.GetItemListInTrack("video", 1) or [])
    print(f"roughcut: built '{name}': {placed} of {len(m['pieces'])} shots on V1"
          + (f" ({misses} FAILED to place)" if misses else "")
          + (f" ({short} came out short: check for gaps)" if short else "")
          + f", {len(m['angles'])} synced b-cam angle(s) stacked")
print("roughcut: V1 is the cut; V2 the main angle and V3 up the synced b-cam angles (switched off). "
      "Yellow markers = laughs, purple = the comic walks during that shot (Smart Reframe it). Every audience reaction is in 'roughcut multicam/Audience reactions', marked at the "
      "reaction. If the b-cam shots look sideways, set BCAM_ROTATE = 90 at the top of this script and run it again.")
'''


def fill_zoom(path: str) -> float:
    """The zoom that fills a 1080x1920 timeline with a b-cam clip at 1:1 pixels, its rotation applied (a camera
    held sideways records a landscape file marked "rotate 90")."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", path],
                         capture_output=True, text=True).stdout
    try:
        st = json.loads(out)["streams"][0]
        w, h = int(st["width"]), int(st["height"])
    except (ValueError, KeyError, IndexError):
        return 1.0
    rot = next((abs(int(float(d["rotation"]))) for d in st.get("side_data_list", []) if "rotation" in d),
               abs(int(st.get("tags", {}).get("rotate", 0) or 0)))
    if rot % 180 == 90:
        w, h = h, w
    return round(max(1080 / w, 1920 / h), 4)


def timeline_rates(fps: float) -> list[str]:
    for nominal in (23.976, 29.97, 59.94):
        if abs(fps - nominal) < 0.01:
            return [str(round(fps, 3)), str(nominal)]
    return [str(round(fps))]


def write_resolve_script(moments: list[dict], source: str, src_w: int, src_h: int, out: Path, cube: str | None,
                         board: dict | None = None, reactions: list[dict] | None = None) -> Path:
    """The Resolve script for one set's moments. reactions: the audience shots to collect in their own folder."""
    from .resolve_export import transforms

    zooms = {}

    def zoom_of(path):
        if path not in zooms:
            zooms[path] = fill_zoom(path)
        return zooms[path]

    src_fps = recap.video_fps(source)
    lut = None
    if cube and Path(cube).exists():
        lut = str((Path(out) / "slog3_to_rec709.cube").resolve())
        Path(lut).write_bytes(Path(cube).read_bytes())
    plan_moments = []
    for m in moments:
        pick, pieces, cams = m["pick"], m["pieces"], m["cams"]
        lookup = m.get("lookup", cams)
        counts = recap.frame_counts([(p["t0"], p["t1"]) for p in pieces], 0.0)
        total = sum(counts)
        layer = transforms("face", pick.get("main_cx", 0.5), src_w, src_h)[0]
        rec, plan_pieces, walks = 0, [], []
        for p, n in zip(pieces, counts):
            if p["angle"] == "main":
                # one clip per stretch, framed where the comic mostly is: no reframe cuts, ready for Smart Reframe
                c = resting_place(p["keys"]) if p.get("keys") else pick.get("main_cx", 0.5)
                framing_c = transforms("face", c, src_w, src_h)[0]
                plan_pieces.append({"angle": "main", "path": str(Path(source).resolve()),
                                    "src_in": int(round((pick["start"] + p["t0"]) * src_fps)), "frames": n,
                                    "rec": rec, "zoom": framing_c["zoom"], "pan": framing_c["pan"]})
                if p.get("keys") and moves(p["keys"]):
                    walks.append(rec)
            else:
                c = lookup[p["angle"]]
                f = recap.video_fps(c["path"])
                plan_pieces.append({"angle": p["angle"], "path": str(Path(c["path"]).resolve()),
                                    "src_in": int(round(p["cam_in"] * f)), "frames": max(1, int(round(n * f / recap.FPS))),
                                    "rec": rec, "lut": bool(c.get("cube")), "zoom": zoom_of(c["path"])})
            rec += n
        angles = []
        for c in cams.values():
            f = recap.video_fps(c["path"])
            a = int(round(c["from_t"] * recap.FPS))
            angles.append({"name": c["name"], "path": str(Path(c["path"]).resolve()), "rec": a,
                           "src_in": int(round((c["from_t"] + c["shift"]) * f)),
                           "frames": max(1, int(round((c["to_t"] - c["from_t"]) * f))), "lut": bool(c.get("cube")),
                           "zoom": zoom_of(c["path"])})
        markers = [{"frame": int(round(lg["start"] * recap.FPS)), "color": "Yellow", "name": f"laugh ({lg.get('size', '')})",
                    "note": ""} for lg in m["laughs"] if 0 <= lg["start"] < total / recap.FPS]
        markers += [{"frame": f, "color": "Purple", "name": "comic moves",
                     "note": "the comic walks during this shot: Smart Reframe it (the preview MP4 pans with them)"}
                    for f in walks]
        entry = {"name": m["name"], "pieces": plan_pieces, "angles": angles, "frames": int(round(total * src_fps / recap.FPS)),
                 "main_in": int(round(pick["start"] * src_fps)), "zoom": layer["zoom"], "pan": layer["pan"],
                 "markers": markers}
        if board:
            bf = recap.video_fps(board["path"]) if Path(board["path"]).suffix.lower() in stills.VIDEO_EXTS else recap.FPS
            entry["board_in"] = int(round((pick["start"] + board["shift"]) * bf))
            entry["board_frames"] = int(round(total * bf / recap.FPS))
        plan_moments.append(entry)
    plan_reactions = []
    for c in reactions or []:
        level = (c.get("energy", 3) - 1) / 4
        plan_reactions.append({"path": str(Path(c["path"]).resolve()),
                               "frame": int(round(c.get("seen_t", 0.0) * recap.video_fps(c["path"]))),
                               "level": "big" if level >= 0.7 else "medium" if level >= 0.4 else "small",
                               "note": str(c.get("note", ""))})
    plan = {"source": str(Path(source).resolve()), "moments": plan_moments, "lut": lut, "reactions": plan_reactions,
            "rates": timeline_rates(src_fps),
            "board": str(Path(board["path"]).resolve()) if board else None}
    path = Path(out) / "resolve_multicam_timelines.py"
    path.write_text(RESOLVE_SCRIPT.replace("__PLAN__", json.dumps(plan)).replace("__PATH__", str(path.resolve())))
    return path


# ---- the run --------------------------------------------------------------------------------------------------------

def find_pick_folders(inputs) -> list[Path]:
    found = []
    for p in map(Path, inputs):
        if (p / "clips.json").exists():
            found.append(p)
        elif p.is_dir():
            found += sorted(q.parent for q in p.glob("*/clips.json"))
    return found


def pauses_in(folder: Path, start: float, end: float) -> list[float]:
    """Ends of transcript lines inside a moment (natural places to change angle), relative to its start."""
    try:
        segs = json.loads((folder / "transcript.json").read_text())["segments"]
    except (OSError, ValueError, KeyError):
        return []
    return [round(s["end"] - start, 3) for s in segs if start + 0.5 < s["end"] < end - 0.5]


def run(inputs, bcam: str, out: Path, board: str | None = None, use_llm: bool = True, log: str = "auto",
        exposure: float = 1.0, max_minutes: float = 60.0, render_video: bool = True, model: str | None = None,
        borrow: bool = True, use_panns: bool = True) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    out = Path(out)
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    folders = find_pick_folders(inputs)
    if not folders:
        raise SystemExit("No picks found: point at a roughcut output folder with a clips.json, or a folder of them.")
    sets = {}
    for f in folders:
        info = json.loads((f / "clips.json").read_text())
        src = info["source"]
        if not Path(src).exists():
            print(f"  skipping {f.name}: its source {src} isn't reachable")
            continue
        sets[f.name] = {"folder": f, "source": src, "picks": info["clips"]}
    sources = {str(Path(v["source"]).resolve()) for v in sets.values()}
    cams = [v for v in stills.find_videos([bcam], max_minutes) if str(Path(v).resolve()) not in sources]
    print(f"Syncing {len(cams)} b-cam clip(s) to {len(sets)} recording(s) by sound")
    synced = sync({k: v["source"] for k, v in sets.items()}, cams, work)
    print(f"  {len(synced)} clip(s) found their place; {len(cams) - len(synced)} were shot outside these recordings")
    board_info = None
    if board:
        board_info = {"path": board, "shifts": board_shifts(board, {k: v["source"] for k, v in sets.items()})}
        print(f"  board audio synced to {len(board_info['shifts'])} of {len(sets)} recording(s)")

    # look at the b-cam clips: scan them, and have Claude label them. All of them when reactions may be borrowed
    # (an audience shot from anywhere in the night), else only those synced over a pick.
    from .media import probe
    needed = {}
    for k, s in sets.items():
        for pick in s["picks"]:
            for c in covering(pick["start"], pick["end"], k, synced):
                needed[c["name"]] = synced[c["name"]]
    if borrow:
        for v in cams:
            n = Path(v).name
            if n not in needed:
                try:
                    needed[n] = synced.get(n) or {"path": str(v), "duration": probe(str(v)).duration}
                except Exception:
                    pass
    cube_path = None
    if log != "none":
        from .series.lut import write_cube
        cube_path = str(write_cube(work / f"slog3_{exposure:g}.cube", exposure=exposure))

    def look(item):
        name, s = item
        v = s["path"]
        cube = cube_path if log == "slog3" else None if log == "none" else \
            (cube_path if stills.is_log([stills.grab(v, s["duration"] * q, 480) for q in (0.2, 0.5, 0.8)]) else None)
        return name, {"name": name, "video": v, "path": v, "cube": cube, "duration": s["duration"],
                      "rows": stills.cached_scan(v, cube, 0.5, work / "scan", exposure), "windows": {}}

    print(f"Scoring {len(needed)} b-cam clip(s)" + ("" if borrow else " that cover a moment"))
    with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as ex:
        looked = dict(ex.map(look, needed.items()))
    from . import laughs as laugh_model
    panns = use_panns and laugh_model._panns_available()
    print(f"Listening to each b-cam clip for laughter ({'PANNS' if panns else 'loudness only: no laughter, so a '
          'borrowed reaction is matched to the laugh by how it looks alone'})")
    for i, c in enumerate(looked.values(), 1):
        audio = recap.clip_audio(c["video"], work / "scan", panns)
        recap.attach_audio(c["rows"], audio)
        c["heard"] = audio.get("by") == "PANNS"
        print(f"\r  {i}/{len(looked)}", end="", flush=True)
    print()
    labeled = list(looked.values())
    framing_at = {}                                     # (set, pick start) -> where the comic is in the main angle

    tracks = {}

    def comic_track(k, pick):
        key = (k, pick["start"])
        if key not in tracks:
            tracks[key] = track(sets[k]["source"], pick["start"], pick["end"], work / "track")
        return tracks[key]

    def comic_x(k, pick):
        """Where the comic mostly stands during a pick (for the frame Claude sees, and the stacked main angle)."""
        key = (k, pick["start"])
        if key not in framing_at:
            seen = [x for _, x in comic_track(k, pick) if x is not None]
            framing_at[key] = float(np.median(seen)) if seen else \
                main_framing(sets[k]["source"], pick["start"], pick["end"])
        return framing_at[key]

    comics = {}                                         # set -> Claude's label for the comic on stage in it
    if use_llm and labeled:
        frames = []
        for c in labeled:
            top = (max(c["rows"], key=lambda r: r["score"] + 4.0 * r.get("laugh", 0.0)) if c["rows"]
                   else {"t": c["duration"] / 2})                  # Claude sees the most reactive moment
            c["seen_t"], c["box"] = top["t"], top.get("box")
            frames.append(stills.grab(c["video"], top["t"], 960, c["cube"]))
        # one stage tile per set: the comic on the main angle, so Claude can spot them in an audience shot
        refs = []
        for k, s in sets.items():
            if borrow and s["picks"]:
                pick = s["picks"][0]
                f = stills.grab(s["source"], (pick["start"] + pick["end"]) / 2, 1920)
                if f is not None:
                    h, w = f.shape[:2]
                    cw = min(w, h * 9 // 16)
                    x = int(min(max(comic_x(k, pick) * w - cw / 2, 0), w - cw))
                    refs.append(({"name": f"main angle of {k}", "set": k}, f[:, x:x + cw]))
        keep = [i for i, f in enumerate(frames) if f is not None]
        labeled = [labeled[i] for i in keep] + [r for r, _ in refs]
        frames = [frames[i] for i in keep] + [f for _, f in refs]
        pages = [stills.contact_sheet(frames[i:i + stills.SHEET_TILES],
                                      range(i + 1, i + 1 + len(frames[i:i + stills.SHEET_TILES])),
                                      [c.get("box") for c in labeled[i:i + stills.SHEET_TILES]])
                 for i in range(0, len(labeled), stills.SHEET_TILES)]
        try:
            recap.apply_tags(labeled, recap.tag_with_llm(pages, len(labeled), model))
            for r, _ in refs:
                if r.get("kind") == "stage" and r.get("person"):
                    comics[r["set"]] = r["person"]
            labeled = [c for c in labeled if "set" not in c]
            print("  Claude: " + ", ".join(f"{sum(c.get('kind') == k for c in labeled)} {k}"
                                          for k in ("stage", "crowd", "room", "other"))
                  + (f"; recognised the comic on stage in {len(comics)} of {len(refs)} set(s)" if refs else ""))
        except Exception as e:
            print(f"  Claude's labels unavailable ({str(e).splitlines()[0] if str(e) else type(e).__name__}); "
                  "b-cam clips are treated as stage angles, no audience shots")
            for c in labeled:
                c.setdefault("kind", "stage")
    else:
        for c in labeled:
            c.setdefault("kind", "stage")

    for name, c in looked.items():
        c["master"] = synced.get(name, {}).get("master")
    pool = [c for c in looked.values() if c.get("kind") == "crowd" and c.get("engaged", True)] if borrow else []
    if borrow:
        print(f"  {len(pool)} audience shot(s) with visible reactions can be borrowed for laughs no synced shot covers")
    summary = {"sets": {}}
    used, last = {}, set()                              # across all picks, in order: who was shown, and in the last one
    for k, s in sets.items():
        media = probe(s["source"])
        set_out = out / k
        set_out.mkdir(parents=True, exist_ok=True)
        moments = []
        set_pool = borrowable(pool, comics.get(k))
        if borrow and len(set_pool) < len(pool):
            print(f"  {k}: {len(pool) - len(set_pool)} audience shot(s) not borrowed: "
                  + (f"they show {comics[k]}, the comic on stage" if comics.get(k) else
                     "they show a performer, and Claude couldn't tell which comic is on stage"))
        for n, pick in enumerate(s["picks"], 1):
            dur = pick["end"] - pick["start"]
            cams = {}
            for c in covering(pick["start"], pick["end"], k, synced):
                if c["name"] in looked and looked[c["name"]].get("kind") != "other":
                    cams[c["name"]] = dict(looked[c["name"]], **{x: c[x] for x in ("from_t", "to_t", "shift")})
            laughs = [dict(lg, start=round(lg["start"] - pick["start"], 3), end=round(lg["end"] - pick["start"], 3))
                      for lg in pick.get("laughs", []) if pick["start"] <= lg["start"] < pick["end"]]
            pieces = plan_cut(dur, laughs, pauses_in(s["folder"], pick["start"], pick["end"]), list(cams.values()),
                              set_pool, used, k, last)
            last = {p["who"] for p in pieces if p.get("kind") == "crowd"}
            lookup = dict({c["name"]: c for c in set_pool}, **cams)
            cx = comic_x(k, pick)
            pick = dict(pick, main_cx=cx)
            path_track = comic_track(k, pick)
            share = crop_share(media.width, media.height)
            for p in pieces:
                if p["angle"] == "main":
                    if any(x is not None for _, x in path_track):
                        p["keys"] = camera_path(path_track, p["t0"], p["t1"], share)
                    else:
                        p["keys"] = [(p["t0"], cx), (p["t1"], cx)]
            walking = sum(moves(p["keys"]) for p in pieces if p.get("keys"))
            name = f"{n:02d} {pick.get('title') or k}"[:60]
            moments.append({"name": name, "pick": pick, "pieces": pieces, "cams": cams, "lookup": lookup,
                            "laughs": laughs})
            cutaways = sum(p["angle"] != "main" for p in pieces)
            crowds = sum(p.get("kind") == "crowd" for p in pieces)
            borrowed = sum(p.get("synced") is False for p in pieces)
            print(f"  {k} #{n}: {dur:.0f}s, {len(cams)} synced b-cam angle(s), {cutaways} cutaway(s) "
                  f"({crowds} to the audience, {borrowed} borrowed), the framing follows the comic"
                  + (f" ({walking} pan(s) in the preview)" if walking else ""))
            if render_video:
                b = {"path": board, "shift": board_info["shifts"][k]} if board_info and k in board_info["shifts"] else None
                render_moment(pick, s["source"], media.width, media.height, pieces, lookup,
                              set_out / f"{n:02d}_multicam.mp4", work / k / f"{n:02d}", b)
        reactions = {c["name"]: c for c in set_pool}
        for m in moments:
            reactions.update({n: c for n, c in m["cams"].items() if c.get("kind") == "crowd" and c.get("engaged", True)})
        script = write_resolve_script(moments, s["source"], media.width, media.height, set_out, cube_path,
                                      {"path": board, "shift": board_info["shifts"][k]}
                                      if board_info and k in board_info["shifts"] else None,
                                      sorted(reactions.values(), key=lambda c: c["name"]))
        def labels(m):
            names = set(m["cams"]) | {p["angle"] for p in m["pieces"] if p["angle"] != "main"}
            return {n: {x: m["lookup"][n].get(x) for x in ("kind", "engaged", "performer", "energy", "note")}
                    for n in sorted(names)}

        (set_out / "multicam.json").write_text(json.dumps(
            [{k2: v for k2, v in m.items() if k2 not in ("cams", "lookup")}
             | {"angles": sorted(m["cams"]), "labels": labels(m)} for m in moments], indent=1, default=str))
        summary["sets"][k] = {"moments": len(moments), "resolve": str(script)}
        print(f"  Resolve: exec(open(\"{script.resolve()}\").read())")
    (out / "multicam_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(prog="roughcut multicam",
                                 description="Cut picked moments between the main camera and synced b-cam angles.")
    ap.add_argument("inputs", nargs="+", help="roughcut output folders with a clips.json (or a folder of them)")
    ap.add_argument("--bcam", required=True, help="folder of b-cam clips (the performer from the audience, the crowd)")
    ap.add_argument("--board", help="the board's audio (synced by sound): used as the dialogue, with the main "
                    "camera's room sound under it, lifted on audience shots")
    ap.add_argument("-o", "--out", help="output folder (default: <first input>_multicam)")
    ap.add_argument("--log", choices=["auto", "slog3", "none"], default="auto", help="b-cam color, as in stills")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--no-llm", action="store_true", help="no Claude labels: b-cam clips are all stage angles")
    ap.add_argument("--no-render", action="store_true", help="write the plans and Resolve script only")
    ap.add_argument("--max-minutes", type=float, default=60.0, help="skip b-cam files longer than this (default 60, "
                    "so a whole-night main recording sitting in the same folder is left out); raise it if the b-cam "
                    "rolled through the whole night")
    ap.add_argument("--no-panns", action="store_true", help="don't listen for laughter in the b-cam clips")
    ap.add_argument("--synced-only", action="store_true", help="only cut to audience shots synced to that laugh; "
                    "don't borrow reactions from elsewhere in the night")
    a = ap.parse_args(argv)
    first = Path(a.inputs[0])
    out = Path(a.out) if a.out else first.parent / f"{first.name}_multicam"
    run(a.inputs, a.bcam, out, a.board, not a.no_llm, a.log, a.exposure, render_video=not a.no_render,
        borrow=not a.synced_only, use_panns=not a.no_panns, max_minutes=a.max_minutes)


if __name__ == "__main__":
    main()
