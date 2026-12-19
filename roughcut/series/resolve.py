"""Write a DaVinci Resolve script that rebuilds every built episode as an editable timeline.

    python -m roughcut.series.resolve PROJECT_DIR

Reads PROJECT_DIR/days/Day N/timeline.json and writes PROJECT_DIR/resolve_build_week.py. In Resolve:
Workspace > Console > Py3, then exec(open(".../resolve_build_week.py").read()).

Each timeline "JV Day N" (1080x1920) gets:
  V1  the original camera clips, cut to the plan, with zoom/punch-in and the series LUT set (handles kept,
      so every cut can still be trimmed)
  V2  baked pieces only where Resolve scripting can't recreate the look: the scripture background blur and
      the opening whoosh-in (graded in). Turn V2 off to see the camera clip underneath.
  Yellow markers show where the finished MP4 pushes in, so you can keyframe those moves your way.
  V3  hook title, scripture text, link pop-up and end card, each its own clip
  V4  film burns, each its own clip
  V5  captions, one clip per caption, so any one can be trimmed, moved or deleted
  A2  whoosh and shutter sound effects
  Subtitles: captions.srt is imported to the Media Pool; drag it onto the timeline if you'd rather edit
  caption text as Resolve subtitles.
Every camera clip is put in one color group, "JV S-Log3 to 709", with the conversion LUT on the group's
pre-clip node, so you can grade the whole week (group post-clip) or one shot (clip nodes) on top of it.
"""
import json
import sys
from pathlib import Path

SCRIPT = r'''# roughcut series: build the week's timelines in DaVinci Resolve.
# Workspace > Console > Py3, then:  exec(open("__PATH__").read())
import json
import os

WEEK = json.loads(r"""__WEEK__""")
PROJECT_NAME = WEEK["project"]
ROTATION = 90   # Sony vertical clips arrive sideways in some Resolve versions; if a day comes out upside down use -90
TILT_SIGN = 1


def get_resolve():
    for getter in (lambda: resolve, lambda: app.GetResolve()):
        try:
            return getter()
        except NameError:
            pass
    import DaVinciResolveScript as bmd
    return bmd.scriptapp("Resolve")


rv = get_resolve()
pm = rv.GetProjectManager()
project = pm.GetCurrentProject()
if project is None or project.GetName() != PROJECT_NAME:
    project = pm.LoadProject(PROJECT_NAME) or pm.CreateProject(PROJECT_NAME)
    if project is None:
        raise SystemExit("Could not open or create the project " + PROJECT_NAME)
project.SetSetting("timelineFrameRate", "23.976")
project.SetSetting("timelineResolutionWidth", "1080")
project.SetSetting("timelineResolutionHeight", "1920")
pool = project.GetMediaPool()
root = pool.GetRootFolder()


def subfolder(parent, name):
    for f in parent.GetSubFolderList():
        if f.GetName() == name:
            return f
    return pool.AddSubFolder(parent, name)


def find_or_import(path, folder):
    path = os.path.abspath(path)
    stack = [root]
    while stack:
        fo = stack.pop()
        stack += fo.GetSubFolderList()
        for c in fo.GetClipList():
            if c.GetClipProperty("File Path") == path:
                return c
    pool.SetCurrentFolder(folder)
    got = pool.ImportMedia([path])
    return got[0] if got else None


def import_sequence(pattern, count, folder):
    pool.SetCurrentFolder(folder)
    got = pool.ImportMedia([{"FilePath": pattern, "StartIndex": 0, "EndIndex": count - 1}])
    return got[0] if got else None


week_bin = subfolder(root, PROJECT_NAME)
src_bin = subfolder(week_bin, "Camera")
sfx_bin = subfolder(week_bin, "SFX")
end_offset = None

# One color group for every camera clip, with the S-Log3 to Rec.709 LUT on its pre-clip node.
group = None
try:
    group = next((g for g in project.GetColorGroupsList() if g.GetName() == "JV S-Log3 to 709"), None) \
        or project.AddColorGroup("JV S-Log3 to 709")
    group.GetPreClipNodeGraph().SetLUT(1, WEEK["lut"])
except Exception as e:
    print("Color group not available in this Resolve version (", e, "); setting the LUT on each clip instead.")
    group = None


def place(info):
    global end_offset
    if end_offset:
        info["endFrame"] += end_offset
    placed = pool.AppendToTimeline([info])
    if not placed:
        return None
    item = placed[0]
    if end_offset is None:
        want = info["endFrame"] - info["startFrame"] + 1
        end_offset = 1 if want - item.GetDuration() == 1 else 0  # only the 1-frame endFrame quirk
    return item


for day in WEEK["days"]:
    day_bin = subfolder(week_bin, day["name"])
    tl_name, k = day["name"], 2
    timeline = pool.CreateEmptyTimeline(tl_name)
    while timeline is None and k < 30:
        timeline = pool.CreateEmptyTimeline(f"{day['name']} ({k})")
        k += 1
    timeline.SetSetting("useCustomSettings", "1")
    timeline.SetSetting("timelineResolutionWidth", "1080")
    timeline.SetSetting("timelineResolutionHeight", "1920")
    timeline.SetSetting("timelineInputResMismatchBehavior", "scaleToFit")
    for _ in range(4):
        timeline.AddTrack("video")
    timeline.AddTrack("audio", "stereo")
    project.SetCurrentTimeline(timeline)
    start = timeline.GetStartFrame()
    misses = 0

    for row in day["rows"]:
        clip = find_or_import(row["src"], src_bin)
        res = (clip.GetClipProperty("Resolution") or "3840x2160").lower().split("x")
        landscape = int(res[0]) > int(res[1])
        base = 1920 / 1080 if landscape else 1.0
        it = place({"mediaPoolItem": clip, "startFrame": row["src_in"], "endFrame": row["src_in"] + row["frames"] - 1,
                    "trackIndex": 1, "recordFrame": start + row["rec"]})
        if it is None:
            misses += 1
            continue
        z = base * row["zoom"]
        it.SetProperty("ZoomX", z)
        it.SetProperty("ZoomY", z)
        if landscape:
            it.SetProperty("RotationAngle", ROTATION)
        it.SetProperty("Pan", row["pan"])
        it.SetProperty("Tilt", row["tilt"] * TILT_SIGN)
        done = False
        if group is not None:
            try:
                done = bool(it.AssignToColorGroup(group))
            except Exception:
                done = False
        if not done:
            try:
                it.SetLUT(1, WEEK["lut"])
            except Exception as e:
                print("LUT not set:", e)
        if row.get("marker"):
            mk = row["marker"]
            timeline.AddMarker(mk["frame"], "Yellow", mk["name"], mk["note"], mk["duration"])
        if row.get("baked"):
            b = find_or_import(row["baked"], day_bin)
            if b is not None:
                place({"mediaPoolItem": b, "startFrame": 0, "endFrame": row["frames"] - 1,
                       "trackIndex": 2, "recordFrame": start + row["rec"], "mediaType": 1})

    gfx_bin = subfolder(day_bin, "Graphics")
    for el in day["elements"]:
        seq = import_sequence(el["pattern"], el["count"], gfx_bin)
        if seq is None or place({"mediaPoolItem": seq, "startFrame": 0, "endFrame": el["count"] - 1,
                                 "trackIndex": el["track"], "recordFrame": start + el["start"], "mediaType": 1}) is None:
            print(day["name"], "could not place", el["kind"], "at frame", el["start"])
    if day.get("srt"):
        pool.SetCurrentFolder(day_bin)
        pool.ImportMedia([day["srt"]])

    for s in day["sfx"]:
        a = find_or_import(s["file"], sfx_bin)
        if a is not None:
            n = int(a.GetClipProperty("Frames") or 12)
            place({"mediaPoolItem": a, "startFrame": 0, "endFrame": n - 1, "trackIndex": 2,
                   "recordFrame": start + s["rec"], "mediaType": 2})
    print("roughcut:", day["name"], "built" + (f", {misses} pieces failed" if misses else ""))

print("roughcut: done. Check one day first: if the picture is sideways or upside down, change ROTATION at the top and run again.")
'''


def build_week(project: Path) -> Path:
    days = []
    lut = None
    for tj in sorted(project.glob("days/Day */timeline.json"), key=lambda p: int(p.parent.name.split()[-1])):
        t = json.loads(tj.read_text())
        st = t.get("style") or json.loads((project / "style/jv_style.json").read_text())
        cam = st["camera"]
        lut = t["lut"]
        rows = []
        segs = t["segments"]
        fps = t["fps"]
        for i, r in enumerate(t["rows"]):
            z = cam["tight_zoom"] if r["cam"] in ("tight", "blur") else cam["wide_zoom"]
            ex, ey = r.get("eye", (0.5, 0.3))
            # Zoom happens about the frame centre in Resolve; shift the picture so the eyes stay where they are
            # in the wide shot. Pan: + moves right (x 1080/1920 units); Tilt: + moves up (x 1920/1080 units).
            pan = (ex - 0.5) * (1 - z) * 1080 * (1080 / 1920)
            tilt = -(ey - 0.5) * (1 - z) * 1920 * (1920 / 1080)
            # Bake only what Resolve scripting can't rebuild (scripture blur, the opening whoosh-in). Push-ins and
            # drifts stay live on V1 (static framing) with a marker, so the grade and framing stay editable.
            baked = r["section"] == "scripture" or i == 0
            src = str(Path(t["clips"]) / f"{r['clip']}.MP4")
            mv = r.get("move")
            marker = None
            if mv and i != 0:
                at = r["rec"] + (int(round(mv.get("at", 0) * fps)) if mv["type"] == "push" else 0)
                marker = {"frame": at, "name": "Push-in" if mv["type"] == "push" else "Slow push",
                          "note": f"Final MP4 zooms to {mv['to']}x here" + (" over the whole shot" if mv["type"] != "push" else ""),
                          "duration": 1 if mv["type"] == "push" else r["frames"]}
            rows.append({"src": src, "src_in": int(round(r["in"] * fps)), "frames": r["frames"], "rec": r["rec"],
                         "zoom": z, "pan": round(pan, 2), "tilt": round(tilt, 2), "baked": segs[i] if baked else None, "marker": marker})
        m = t["marks"]
        half = st["transitions"]["into_scripture"]["frames"] // 2
        fx = Path(t["fx"])
        sfx = [{"file": str(fx / st["sfx"]["open"]), "rec": 0}]
        for peak in (m.get("scr_start"), m.get("scr_end")):
            if peak is not None:
                sfx.append({"file": str(fx / st["sfx"]["into_scripture"]), "rec": max(peak - half, 0)})
        days.append({"name": t["name"], "rows": rows, "sfx": sfx, "elements": t.get("elements", []), "srt": t.get("srt")})
    week = {"project": project.name, "lut": lut, "days": days}
    out = project / "resolve_build_week.py"
    out.write_text(SCRIPT.replace("__WEEK__", json.dumps(week, indent=1)).replace("__PATH__", str(out)))
    return out


if __name__ == "__main__":
    print(build_week(Path(sys.argv[1])))
