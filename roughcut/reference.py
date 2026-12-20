"""Reference videos and a written direction for recap mode.

    roughcut recap CLIPS --song SONG --reference past_recap.mp4 --reference another.mp4 --prompt "worship night..."

A reference is a finished edit whose feel you want: your own past recap, a client's favorite, anything. roughcut
measures what can be measured (how long shots run, whether the cuts sit on the music, whether it opens with a fast
flash of faces) and Claude looks at frames from it, together with your --prompt, and writes a short style brief: how
often to show the audience, how to open and end, what to favor and what to avoid. The brief steers the edit; it
doesn't copy the reference.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

DEFAULT_STYLE = {
    # pace and rhythm
    "target": 0.8,          # average shot length after the drop, seconds
    "min_shot": 0.3,
    "max_shot": 2.0,
    "on_hits": True,        # cut on the beat and the snare (True) or only on the beat (False)
    # structure: neutral defaults; a prompt or a reference turns techniques on
    "crowd_every": 3,       # a crowd shot after about every few stage shots (about a quarter of the edit)
    "flash": False,         # a roll call of performers' faces into the drop
    "handoffs": 0,          # host-to-performer hand-offs to place, 0 to 3
    "angle_runs": False,    # the same moment from two or three framings back to back (wide, medium, close)
    "open_room": True,      # open on the room
    "end_on": "crowd",      # crowd, stage or room
    "story_order": False,   # shots in the order they were filmed, so the edit follows the event
    "favor": [],
    "avoid": [],
    "notes": "",
    "prompt": "",
    "from": "defaults",
}


def scene_cuts(path: str, threshold: float = 0.3) -> list[float]:
    """Times where the picture changes completely: the edit's cuts."""
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-an", "-vf",
                          f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL).stderr
    times = []
    for part in out.split("pts_time:")[1:]:
        try:
            times.append(float(part.split()[0]))
        except (ValueError, IndexError):
            pass
    return sorted(times)


def bursts(lengths, short: float = 0.2, run: int = 4) -> int:
    """How many fast flashes the edit has: runs of at least `run` shots each shorter than `short` seconds."""
    count, streak = 0, 0
    for x in list(lengths) + [99.0]:
        if x < short:
            streak += 1
        else:
            if streak >= run:
                count += 1
            streak = 0
    return count


def cuts_on_hits(path: str, cuts: list[float]) -> bool | None:
    """Whether the edit's cuts sit on the music's hits. None when the reference has no usable audio.

    A picture cut and the audio hit it follows are measured a little differently (the cut is found on its first new
    frame, the hit at its peak), so a careful editor's cuts all sit a steady few hundredths of a second off the hits.
    What gives them away is that steadiness: their offsets cluster tightly, where cuts placed without regard to the
    music scatter. Flash-montage cuts (a few frames apart) are left out; they follow their own rule."""
    try:
        import librosa

        from .recap import load_song

        y = load_song(path)
    except (SystemExit, Exception):
        return None
    main = [c for i, c in enumerate(cuts)
            if (i == 0 or c - cuts[i - 1] > 0.2) and (i + 1 == len(cuts) or cuts[i + 1] - c > 0.2)]
    if len(y) < 22050 * 3 or len(main) < 4:
        return None
    onsets = librosa.onset.onset_detect(y=y, sr=22050, units="time")
    if len(onsets) < 4:
        return None

    def steady(times):
        offs = np.array([t - onsets[np.argmin(np.abs(onsets - t))] for t in times])
        return float(np.mean(np.abs(offs - np.median(offs)) < 0.035))

    rnd = np.random.default_rng(0).uniform(min(main), max(main), 300)
    return steady(main) - steady(rnd) > 0.2


def measure(path: str) -> dict:
    """What can be measured about one reference."""
    from .stills import duration

    d = duration(str(path))
    cuts = [c for c in scene_cuts(path) if 0.05 < c < d - 0.05]
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c - cuts[i - 1] > 0.04]
    marks = [0.0] + cuts + [d]
    lengths = np.diff(marks)
    normal = lengths[lengths >= 0.2] if (lengths >= 0.2).any() else lengths
    return {"file": Path(path).name, "path": str(path), "duration": round(d, 2), "shots": len(lengths),
            "cuts": [round(c, 3) for c in cuts], "median": round(float(np.median(normal)), 3) if len(normal) else None,
            "p10": round(float(np.percentile(normal, 10)), 3) if len(normal) else None,
            "p90": round(float(np.percentile(normal, 90)), 3) if len(normal) else None,
            "bursts": bursts(lengths), "on_hits": cuts_on_hits(path, cuts)}


def combine(measures: list[dict], style: dict | None = None) -> dict:
    """The measured pace of all references together, on top of the defaults."""
    style = dict(style or DEFAULT_STYLE)
    m = [x for x in measures if x.get("median")]
    if not m:
        return style
    style["target"] = float(np.clip(np.median([x["median"] for x in m]), 0.3, 4.0))
    style["min_shot"] = float(np.clip(min(x["p10"] for x in m) * 0.9, 0.2, style["target"]))
    style["max_shot"] = float(np.clip(max(x["p90"] for x in m) * 1.2, style["target"] * 1.5, 8.0))
    style["flash"] = any(x["bursts"] for x in m)   # a hint: the brief has the final say
    votes = [x["on_hits"] for x in m if x["on_hits"] is not None]
    style["on_hits"] = (sum(votes) >= len(votes) / 2) if votes else True
    style["from"] = "references"
    return style


def frames(path: str, cuts: list[float], duration: float, most: int = 24) -> list:
    """One frame from the middle of each shot (at most `most`, spread through the edit), as BGR arrays."""
    from .stills import grab

    marks = [0.0] + list(cuts) + [duration]
    mids = [(a + b) / 2 for a, b in zip(marks, marks[1:]) if b - a >= 0.15]
    if len(mids) > most:
        mids = [mids[round(i * (len(mids) - 1) / (most - 1))] for i in range(most)]
    return [f for f in (grab(path, t, 480) for t in mids) if f is not None]


BRIEF_PROMPT = """You are briefing an automatic editor that cuts event b-roll (a comedy show, a church service, a
concert, a conference, a wedding) to music for a short recap video with no dialogue. Its shots are "stage"
(performers, speakers, worship leaders, bands), "crowd" (the audience) and "room" (the venue, signs, wide shots).

{refs}{prompt}
Write the style brief as JSON. Every technique below is off or neutral unless the references show it or the
direction asks for it:
- crowd_share: the share of shots that show the audience, 0 to 0.5
- open_with_room: whether to open on the venue/room before the people
- roll_call: whether to open with a fast flash of performers' faces (a couple of frames each) into the first drop
- handoffs: how many host-to-performer hand-offs to include (the host greeting, hugging or handing the mic to the
  next act), 0 to 3
- angle_runs: whether to show one moment from two or three framings back to back (wide, then medium, then close on
  the same person) instead of one shot per moment
- cut_on: "beat_and_snare" (cuts on the beat and the snare's off-beat accents) or "beat" (on the beat only)
- end_on: "crowd", "stage" or "room"
- story_order: whether the shots should follow the order the event happened (arrival, then the program, then the
  close), as when the direction asks to keep the order of service or tell the day's story; otherwise false
- favor: up to 6 short phrases for moments to favor; avoid: up to 6 for moments to avoid
- notes: one or two sentences on the feel to aim for
Base it on what the references actually do, as their notes ask, and what the direction asks for. A reference's
note says what to take from it and what to leave; when anything disagrees, the direction wins. A reference may
close on a logo or end card; the editor adds its own end card, so judge it by the real shots before that."""

BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "crowd_share": {"type": "number"}, "open_with_room": {"type": "boolean"}, "roll_call": {"type": "boolean"},
        "handoffs": {"type": "integer"}, "angle_runs": {"type": "boolean"},
        "cut_on": {"type": "string", "enum": ["beat_and_snare", "beat"]},
        "end_on": {"type": "string", "enum": ["crowd", "stage", "room"]}, "story_order": {"type": "boolean"},
        "favor": {"type": "array", "items": {"type": "string"}}, "avoid": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"}},
    "required": ["crowd_share", "open_with_room", "roll_call", "handoffs", "angle_runs", "cut_on", "end_on",
                 "story_order", "favor",
                 "avoid", "notes"],
    "additionalProperties": False,
}


def brief_with_llm(sheets, measures: list[dict], prompt: str, model: str | None = None) -> dict:
    import base64
    import io

    import anthropic

    from .select import DEFAULT_MODEL

    content = []
    for sheet in sheets:
        buf = io.BytesIO()
        sheet.save(buf, "JPEG", quality=85)
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(buf.getvalue()).decode()}})
    refs = ""
    if measures:
        refs = "The images are contact sheets of the reference edits, one frame per shot, in order. Measured:\n" + \
               "".join(f"- {m['file']}" + (f" (the editor's note on it: {m['note']})" if m.get("note") else "")
                       + f": {m['duration']}s, {m['shots']} shots, typical shot {m['median']}s "
                       f"({m['p10']} to {m['p90']}s), {m['bursts']} fast flash montage(s), cuts "
                       + ("on the music's hits" if m["on_hits"] else "not tied to the music's hits"
                          if m["on_hits"] is not None else "against no usable audio") + "\n" for m in measures)
    direction = f"\nThe editor's direction: {prompt.strip()}\n" if prompt.strip() else ""
    content.append({"type": "text", "text": BRIEF_PROMPT.format(refs=refs, prompt=direction)})
    msg = anthropic.Anthropic().messages.create(
        model=model or DEFAULT_MODEL, max_tokens=2000,
        output_config={"format": {"type": "json_schema", "schema": BRIEF_SCHEMA}},
        messages=[{"role": "user", "content": content}])
    raw = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
    return json.loads(raw)


def apply_brief(style: dict, brief: dict) -> dict:
    """Fold Claude's brief into the style, keeping every value in a sane range."""
    style = dict(style)
    try:
        share = float(np.clip(float(brief.get("crowd_share", 0.25)), 0.0, 0.5))
    except (TypeError, ValueError):
        share = 0.25
    style["crowd_every"] = 0 if share < 0.05 else max(1, int((1 - share) / share + 0.5 + 1e-9))
    for key, field in (("open_room", "open_with_room"), ("flash", "roll_call"), ("angle_runs", "angle_runs"),
                       ("story_order", "story_order")):
        if isinstance(brief.get(field), bool):
            style[key] = brief[field]
    try:
        style["handoffs"] = int(np.clip(int(brief.get("handoffs", style.get("handoffs", 0))), 0, 3))
    except (TypeError, ValueError):
        pass
    if brief.get("cut_on") in ("beat_and_snare", "beat"):
        style["on_hits"] = brief["cut_on"] == "beat_and_snare"
    if brief.get("end_on") in ("crowd", "stage", "room"):
        style["end_on"] = brief["end_on"]
    style["favor"] = [str(x) for x in brief.get("favor", [])][:6]
    style["avoid"] = [str(x) for x in brief.get("avoid", [])][:6]
    style["notes"] = str(brief.get("notes", "")).strip().rstrip("}").strip()
    style["from"] = style.get("from", "defaults") + " + Claude's brief"
    return style


def build_style(references: list, prompt: str, use_llm: bool, work: Path, model: str | None = None) -> dict:
    """Everything above, for a run: measure the references, sheet them, ask Claude for the brief. Each reference is a
    path, or a (path, note) pair whose note says what to take from it ("use its roll call, ignore its pace")."""
    from .stills import contact_sheet

    style = dict(DEFAULT_STYLE, prompt=prompt or "")
    measures = []
    sheets = []
    for i, ref in enumerate(references or [], 1):
        ref, note = (ref, "") if isinstance(ref, (str, Path)) else (ref[0], " ".join(ref[1:]) if len(ref) > 1 else "")
        m = measure(ref)
        m["note"] = note
        measures.append(m)
        f = frames(ref, m["cuts"], m["duration"])
        if f:
            sheet = contact_sheet(f, range(1, len(f) + 1), cols=8, tile_w=160)
            sheet.save(Path(work) / f"reference_{i:02d}.jpg", quality=85)
            sheets.append(sheet)
        print(f"  reference {m['file']}" + (f" ({note})" if note else "") + f": {m['shots']} shots, typical {m['median']}s, "
              f"{m['bursts']} flash montage(s), cuts {'on' if m['on_hits'] else 'off' if m['on_hits'] is not None else '?'} the hits")
    style = combine(measures, style)
    style["prompt"] = prompt or ""
    if use_llm and (measures or (prompt or "").strip()):
        try:
            style = apply_brief(style, brief_with_llm(sheets, measures, prompt or "", model))
        except Exception as e:
            print(f"  Claude's style brief unavailable ({str(e).splitlines()[0] if str(e) else type(e).__name__}); "
                  "using the measured pace only")
    (Path(work) / "style.json").write_text(json.dumps({"style": style, "references": measures}, indent=1))
    return style
