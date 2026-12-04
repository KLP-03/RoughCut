"""Write a DaVinci Resolve script that puts a part's graphics onto a DUPLICATE of its timeline.

The original timeline is never changed. Each graphic is its own clip (V2 side graphics, V3 full screen,
V4 placeholders), placed at its exact frame with the method proven in the Step 1 test (no ripple).
Emphasis rows, placeholders and edit-list notes become timeline markers.
"""
import json
from pathlib import Path

from .editlist import TYPES, options as row_options
from .render import TEMPLATE_FOR, seq_dir, seq_info
from .timecode import START, sec_to_frame, tc_to_frames, tc_to_sec

MARKER_COLOR = {"emphasis": "Purple", "placeholder": "Red", "note": "Yellow", "jumpcut": "Red"}

SCRIPT = r'''# roughcut graphics mode: add graphics to a duplicate of "__TIMELINE__".
# Open the project in Resolve, then Workspace > Console (Py3) and run:
#   exec(open("__PATH__").read())
# Your original timeline is not changed. Re-running makes a fresh duplicate.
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


rv = get_resolve()
rv.OpenPage("edit")
project = rv.GetProjectManager().GetCurrentProject()
pool = project.GetMediaPool()

src = None
for i in range(1, project.GetTimelineCount() + 1):
    tl = project.GetTimelineByIndex(i)
    if " ".join(tl.GetName().split()).lower() == " ".join(PLAN["timeline"].split()).lower():  # ignore case and spacing
        src = tl
        break
if src is None:
    raise SystemExit("No timeline named " + repr(PLAN["timeline"]) + " in this project.")

names = {project.GetTimelineByIndex(i).GetName() for i in range(1, project.GetTimelineCount() + 1)}
new_name, n = PLAN["timeline"] + " + graphics", 2
while new_name in names:
    new_name, n = PLAN["timeline"] + " + graphics (%d)" % n, n + 1
project.SetCurrentTimeline(src)
tl = src.DuplicateTimeline(new_name)
if not tl:
    raise SystemExit("Resolve could not duplicate the timeline.")
project.SetCurrentTimeline(tl)
print("Working on", repr(new_name), "(original untouched)")
for _ in range(10):  # add video tracks until there are enough (bounded, never loops forever)
    if tl.GetTrackCount("video") >= PLAN["tracks"]:
        break
    if not tl.AddTrack("video"):
        tl.AddTrack("video", "")
print("Video tracks on the new timeline:", tl.GetTrackCount("video"), "(need %d)" % PLAN["tracks"])

# Half-screen panels: lay a copy of the ORIGINAL timeline (nested, video only) on V2 for exactly those stretches and
# move it right, so her face sits in the right half while the panel covers the left. Your angle edits in the original
# timeline flow through. The graphics go on V3 and up.
SHIFT = PLAN.get("shift") or {}
if SHIFT.get("spans"):
    # The slide is eased frame by frame (Resolve's scripting can't set keyframes): for the first 13 frames each frame is
    # its own short clip moved a little further, with the same ease as the panel sliding in (power3.out); the middle is one
    # clip at the full shift; the last 12 frames ease back (power2.in) as the panel slides out. Plays as one smooth move.
    src_item = src.GetMediaPoolItem()
    start0 = tl.GetStartFrame()
    pan, f_in, f_out = float(SHIFT["pan"]), int(SHIFT.get("in", 13)), int(SHIFT.get("out", 12))

    def put(off, n, x):
        got = pool.AppendToTimeline([{"mediaPoolItem": src_item, "startFrame": off, "endFrame": off + n - 1,
                                      "trackIndex": 2, "recordFrame": start0 + off, "mediaType": 1}])
        if got:
            got[0].SetProperty("Pan", round(x, 2))
        return bool(got)

    shifted = 0
    for sp in SHIFT["spans"]:
        a, n = sp["offset"], sp["frames"]
        fi, fo = min(f_in, n // 3), min(f_out, n // 3)
        ok = True
        for k in range(fi):                       # ease in, frame by frame
            ok &= put(a + k, 1, pan * (1 - (1 - (k + 1) / fi) ** 3))
        if n - fi - fo > 0:                       # hold at the full shift
            ok &= put(a + fi, n - fi - fo, pan)
        for k in range(fo):                       # ease back out
            ok &= put(a + n - fo + k, 1, pan * (1 - ((k + 1) / fo) ** 2))
        if ok and src_item:
            shifted += 1
        else:
            print("  could not add the full shifted copy at", sp["tc"])
    print("Slid her video under %d of %d half-screen stretches (%s px, eased in and out, on V2)." % (shifted, len(SHIFT["spans"]), SHIFT["pan"]))

folder = pool.AddSubFolder(pool.GetRootFolder(), new_name)
if folder:
    pool.SetCurrentFolder(folder)
items = {}
for clip in PLAN["clips"]:
    got = pool.ImportMedia([{"FilePath": clip["path"], "StartIndex": clip["first"], "EndIndex": clip["last"]}])
    if not got:
        print("  could not import", clip["path"])
        continue
    item = got[0]
    props = item.GetClipProperty() or {}
    key = next((k for k in props if "alpha" in k.lower()), None)
    if key:
        item.SetClipProperty(key, "Straight")  # PNG sequences are straight alpha
    items[clip["id"]] = item

start = tl.GetStartFrame()
placed = 0
for clip in PLAN["clips"]:
    item = items.get(clip["id"])
    if not item:
        continue
    info = {"mediaPoolItem": item, "startFrame": 0, "endFrame": clip["frames"] - 1,
            "trackIndex": clip["track"], "recordFrame": start + clip["offset"], "mediaType": 1}
    got = pool.AppendToTimeline([info])
    if got:
        placed += 1
    else:
        print("  could not place", clip["id"], "on V%d" % clip["track"])
print("Placed %d of %d graphics." % (placed, len(PLAN["clips"])))

for m in PLAN["markers"]:
    ok = tl.AddMarker(m["offset"], m["color"], m["name"], m["note"], max(1, m["frames"]))
    if not ok:
        print("  marker not added at", m["tc"], "(another marker may already be on that frame)")
print("Added %d markers. Done." % len(PLAN["markers"]))
'''


def write_script(rows: list[dict], renders_dir: Path, timeline: str, out_path: Path, extra_markers=None,
                 shift_video: bool = False) -> Path:
    renders_dir = Path(renders_dir)
    clips, markers = [], []
    for r in rows:
        if not r["include"]:
            continue
        off = tc_to_frames(r["start"]) - START
        frames = max(1, tc_to_frames(r["end"]) - tc_to_frames(r["start"])) if r["end"] else 1
        if r["type"] in TEMPLATE_FOR:
            info = seq_info(seq_dir(renders_dir.resolve(), r))
            if not info:
                raise SystemExit(f"Missing PNG sequence for {r['id']}: run the render step first.")
            pat, first, last, _ = info
            clips.append({"id": r["id"], "path": pat, "first": first, "last": last, "track": TYPES[r["type"]],
                          "offset": off, "frames": frames})
        if r["type"] in ("emphasis", "placeholder") or r["notes"]:
            kind = r["type"] if r["type"] in ("emphasis", "placeholder") else "note"
            label = {"emphasis": "Emphasis: " + r["text"], "placeholder": "Placeholder: " + r["text"]}.get(kind, r["id"])
            markers.append({"offset": off, "frames": frames if kind != "note" else 1, "color": MARKER_COLOR[kind],
                            "name": label[:60], "note": (r["notes"] or r["subtext"] or r["text"])[:500], "tc": r["start"]})
    for m in extra_markers or []:
        markers.append(m)
    # stretches where her video moves right: every panel row, plus any row with options shift=right
    spans = []
    for r in rows:
        if r["include"] and r["end"] and (r["type"] == "panel" or row_options(r).get("shift") == "right"):
            spans.append([tc_to_frames(r["start"]) - START, tc_to_frames(r["end"]) - START, r["start"]])
    spans.sort()
    merged = []
    for a, b, tc in spans:            # join stretches less than a second apart so her video doesn't bounce
        if merged and a - merged[-1][1] <= 24:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b, tc])
    pan = next((float(row_options(r)["shift_px"]) for r in rows if row_options(r).get("shift_px")), 150.0)
    shift = {"pan": pan, "in": 13, "out": 12, "spans": [{"offset": a, "frames": b - a, "tc": tc} for a, b, tc in merged]}
    if not shift_video:
        # James keyframes her video by hand (slide over, down and a little larger as the panel comes in), so the
        # script only marks each half-screen stretch for him instead of building the stepped V2 copies.
        for a, b, tc in merged:
            markers.append({"offset": a, "frames": b - a, "color": "Cyan", "name": "Half screen: move her video",
                            "note": "Keyframe her video over as the panel slides in, back as it leaves.", "tc": tc})
        shift["spans"] = []
    elif merged:
        for c in clips:
            c["track"] += 1
    plan = {"timeline": timeline, "tracks": max([c["track"] for c in clips] + [3]), "clips": clips, "markers": markers,
            "shift": shift}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = SCRIPT.replace("__TIMELINE__", timeline).replace("__PATH__", str(out_path.resolve()))
    out_path.write_text(text.replace("__PLAN__", json.dumps(plan, indent=1)))
    return out_path
