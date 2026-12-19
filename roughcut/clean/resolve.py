"""Write a DaVinci Resolve script that builds the cleaned edit as a timeline you can keep editing.

The timeline is the original clip, cut into the kept pieces back to back on V1 (with its audio), so every cut
is an ordinary edit point: trim it, extend it, or ripple a removed bit back in from the source. Markers carry
every judgment call, colored by type, with the reason in the note. The source file is only read.

In Resolve: Workspace > Console > Py3, then exec(open(".../resolve_clean_timeline.py").read())
"""
import json
from pathlib import Path

COLORS = {  # marker kind -> (Resolve color, short name)
    "like": ("Yellow", "Filler?"), "so": ("Yellow", "Filler?"), "you know": ("Yellow", "Filler?"),
    "i mean": ("Yellow", "Filler?"), "adverb": ("Yellow", "Filler?"), "kind of": ("Yellow", "Filler?"),
    "right?": ("Yellow", "Filler?"),
    "retake?": ("Red", "Retake?"), "repeat": ("Red", "Retake?"), "aside": ("Red", "Aside?"),
    "opening": ("Red", "Setup?"),
    "pause": ("Purple", "Pause"),
    "unclear": ("Cyan", "Listen"), "stretched": ("Cyan", "Listen"),
}


STANDARD_FPS = [23.976, 24.0, 25.0, 29.97, 30.0, 47.952, 48.0, 50.0, 59.94, 60.0, 119.88, 120.0]


def standard_fps(fps: float) -> float:
    """Phones record variable frame rates (23.9975 for a 24 fps clip); Resolve wants the standard rate."""
    return min(STANDARD_FPS, key=lambda s: abs(s - fps))


def plan(clean: dict, fps: float, media_path: str, name: str) -> dict:
    """Kept ranges as source frames, and markers moved onto the cut timeline."""
    fps = standard_fps(fps)
    pieces, rec = [], 0
    for a, b in clean["keep"]:
        f0, f1 = int(round(a * fps)), int(round(b * fps))
        if f1 - f0 < 2:
            continue
        pieces.append({"src_in": f0, "frames": f1 - f0, "rec": rec, "a": a, "b": b})
        rec += f1 - f0

    def place(t: float) -> tuple[int, int]:
        """(piece index, frames into it) for a source time; a time inside a cut goes to the next edit point."""
        for i, p in enumerate(pieces):
            if t < p["a"]:
                return i, 0
            if t < p["b"]:
                return i, min(p["frames"] - 1, int(round((t - p["a"]) * fps)))
        return len(pieces) - 1, pieces[-1]["frames"] - 1

    markers, used = [], set()
    for m in clean["markers"]:
        if not pieces:
            break
        color, short = COLORS.get(m["kind"], ("Cyan", "Check"))
        i, off = place(m["time"])
        while (i, off) in used and off < pieces[i]["frames"] - 1:   # Resolve keeps one marker per frame
            off += 1
        used.add((i, off))
        markers.append({"piece": i, "offset": off, "color": color, "name": f"{short} {m['kind']}",
                        "note": f"{m['reason']}\n\"{m['text']}\" (source {m['time']:.1f}s)"})
    return {"name": name, "source": media_path, "fps": fps, "pieces": pieces, "markers": markers,
            "frames": rec}


SCRIPT = r'''# roughcut clean mode: build the cleaned timeline in DaVinci Resolve.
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
project = pm.GetCurrentProject() or pm.CreateProject("roughcut clean")
pool = project.GetMediaPool()
root = pool.GetRootFolder()

item, folders = None, [root]
while folders and item is None:
    fo = folders.pop()
    folders += fo.GetSubFolderList()
    for c in fo.GetClipList():
        if c.GetClipProperty("File Path") == PLAN["source"]:
            item = c
            break
bin_ = next((f for f in root.GetSubFolderList() if f.GetName() == "roughcut clean"), None) \
    or pool.AddSubFolder(root, "roughcut clean")
pool.SetCurrentFolder(bin_)
if item is None:
    got = pool.ImportMedia([PLAN["source"]])
    if not got:
        raise SystemExit("roughcut: couldn't import " + PLAN["source"] + ". Is the drive connected?")
    item = got[0]

if project.GetTimelineCount() == 0:   # a fresh project: match the camera clip
    res = (item.GetClipProperty("Resolution") or "").split("x")
    if len(res) == 2:
        project.SetSetting("timelineResolutionWidth", res[0])
        project.SetSetting("timelineResolutionHeight", res[1])
    project.SetSetting("timelineFrameRate", str(PLAN["fps"]))

name, k = PLAN["name"], 2
timeline = pool.CreateEmptyTimeline(name)
while timeline is None and k < 50:      # unique names on reruns: (2), (3)...
    timeline = pool.CreateEmptyTimeline(f"{PLAN['name']} ({k})")
    k += 1
if timeline is None:
    raise SystemExit("roughcut: couldn't create a timeline")
project.SetCurrentTimeline(timeline)

start = timeline.GetStartFrame()
cursor, end_offset, misses, starts = start, None, 0, []
for p in PLAN["pieces"]:
    info = {"mediaPoolItem": item, "startFrame": p["src_in"],
            "endFrame": p["src_in"] + p["frames"] - 1 + (end_offset or 0), "recordFrame": cursor}
    placed = pool.AppendToTimeline([info])
    if not placed:
        misses += 1
        starts.append(None)
        continue
    if end_offset is None:
        end_offset = 1 if p["frames"] - placed[0].GetDuration() == 1 else 0   # only the 1-frame endFrame quirk, never a frame-rate gap
    starts.append(cursor)
    cursor = placed[0].GetEnd()                             # next piece starts where this one really ended

for m in PLAN["markers"]:
    s0 = starts[m["piece"]] if m["piece"] < len(starts) else None
    if s0 is None or not timeline.AddMarker(s0 - start + m["offset"], m["color"], m["name"], m["note"], 1):
        print("roughcut: couldn't add marker", m["name"])

kept = PLAN["frames"] / PLAN["fps"]
print(f"roughcut: built '{timeline.GetName()}': {len(PLAN['pieces']) - misses} pieces, {kept / 60:.0f}:{kept % 60:04.1f}, "
      f"{len(PLAN['markers'])} markers" + (f", {misses} pieces FAILED to place" if misses else ""))
print("roughcut: markers: Yellow = possible filler, Red = possible retake or aside, Purple = shortened pause, "
      "Cyan = listen (unclear word)")
'''


def write_script(clean: dict, fps: float, media_path: str, out_dir: Path, script_path: str | None = None,
                 name: str | None = None) -> Path:
    out = Path(out_dir) / "resolve_clean_timeline.py"
    p = plan(clean, fps, media_path, name or f"{Path(media_path).stem} clean")
    text = SCRIPT.replace("__PLAN__", json.dumps(p)).replace("__PATH__", script_path or str(out))
    out.write_text(text)
    return out
