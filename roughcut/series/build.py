"""Build one episode of a short-form series (hook > scripture > teaching > CTA) from an edit plan.

    python -m roughcut.series.build PLAN.json --style STYLE.json --clips CLIPS_DIR --out DAY_DIR

The plan lists source ranges in order, each tagged with its section and camera ("wide" or "tight").
From that, this writes into DAY_DIR:
  segments/      one graded 1080x1920 piece per plan row (scripture rows get the blurred background)
  graphics/      transparent PNG sequence: hook title, scripture text, link pop-up, film burns
  captions/      transparent PNG sequence: word-by-word captions
  <name>.mp4     the finished episode, ready to review or post
  timeline.json  everything the Resolve script needs to rebuild the edit as an editable timeline
Source clips are only read.
"""
import argparse
import json
import math
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

from PIL import Image

from . import overlays as ov
from .fx import film_burn_frames

W, H = 1080, 1920
FPS = Fraction(24000, 1001)


def run(cmd: list) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit("ffmpeg failed:\n" + " ".join(map(str, cmd)) + "\n" + p.stderr[-3000:])


def frames(sec: float) -> int:
    return int(round(sec * FPS))


# ---------------------------------------------------------------- segments (picture + sound)

def crop_filter(cam: str, st: dict, eye=(0.5, 0.3), src_w=2160, src_h=3840) -> str:
    """Crop for a camera size, anchored on the eyes: the eye point lands on the same spot of the frame it has in
    the uncropped wide shot, so cutting between wide and the punch-in never moves the eye line."""
    c = st["camera"]
    z = c["tight_zoom"] if cam in ("tight", "blur") else c["wide_zoom"]
    cw, ch = src_w / z, src_h / z
    ex, ey = eye
    left = min(max(ex * (src_w - cw), 0), src_w - cw)
    top = min(max(ey * (src_h - ch), 0), src_h - ch)
    return f"crop={int(cw)//2*2}:{int(ch)//2*2}:{int(left)}:{int(top)},scale={W}:{H}:flags=lanczos"


def render_segment(row: dict, i: int, clips: Path, st: dict, lut: Path, out: Path, opener: bool) -> Path:
    """Render one plan row as a graded 1080x1920 piece whose sound is exactly as long as its picture."""
    src = clips / f"{row['clip']}.MP4"
    if not src.exists():
        src = next(clips.glob(f"{row['clip']}.*"))
    n = row["frames"]
    dur = n / float(FPS)
    vf = [f"lut3d={lut}"]
    sc = st["scripture"]
    if row["section"] == "scripture":
        vf += [crop_filter(sc["background"], st, row.get("eye", (0.5, 0.3))), f"gblur=sigma={sc['blur_sigma']}",
               f"colorchannelmixer=rr={sc['darken']}:gg={sc['darken']}:bb={sc['darken']}"]
    else:
        vf.append(crop_filter(row["cam"], st, row.get("eye", (0.5, 0.3))))
    ex, ey = row.get("eye", (0.5, 0.3))
    mv = row.get("move")
    if mv:
        n0 = frames(mv.get("at", 0.0))
        k = mv.get("frames", 6)
        to = mv["to"]
        if mv["type"] == "push":      # quick eased punch-in on an emphasis word, then hold
            p = f"clip((n-{n0})/{k},0,1)"
        else:                          # slow drift in across the whole shot
            p = f"(n/{max(n - 1, 1)})"
        zexpr = f"(1+({to}-1)*({p})*({p})*(3-2*({p})))"
        vf += [f"scale=w='2*trunc({W}*{zexpr}/2)':h='2*trunc({H}*{zexpr}/2)':eval=frame:flags=bicubic",
               f"crop={W}:{H}:(in_w-{W})*{ex}:(in_h-{H})*{ey}"]       # zoom about the eyes
    vf += ["fps=24000/1001", "format=yuv420p"]
    chain = "[0:v]" + ",".join(vf)
    if opener:
        # Whoosh-in: the first frames slide in from the right while zooming out, with motion blur on those
        # frames only. The rest of the shot is untouched.
        o = st["transitions"]["open"]
        k = o["frames"]
        z0 = o["from_zoom"]
        p = f"min(n/{k - 1},1)"
        ease = f"(1-pow(1-{p},3))"
        z = f"({z0}-({z0}-1)*{ease})"
        chain += (f",split[o1][o2];"
                  f"[o1]trim=end_frame={k},setpts=PTS-STARTPTS,"
                  f"scale=w='2*trunc({W}*{z}/2)':h='2*trunc({H}*{z}/2)':eval=frame:flags=bicubic,"
                  f"crop={W}:{H}:x='(in_w-{W})*{ex}*{ease}':y='(in_h-{H})*{ey}',"
                  f"tmix=frames=3,gblur=sigma={o['blur']}:sigmaV=0.01[oa];"
                  f"[o2]trim=start_frame={k},setpts=PTS-STARTPTS[ob];[oa][ob]concat=n=2:v=1:a=0")
    chain += f",trim=end_frame={n},setpts=PTS-STARTPTS[v]"
    fade = 0.012
    af = (f"[1:a]aresample=48000,atrim=0:{dur:.5f},apad=whole_dur={dur:.5f},"
          f"afade=t=in:d={fade},afade=t=out:st={max(dur - fade, 0):.5f}:d={fade},asetpts=PTS-STARTPTS[a]")
    dest = out / f"seg_{i:03d}.mov"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-ss", f"{row['in']:.4f}", "-t", f"{dur + 0.5:.4f}", "-i", str(src),
         "-ss", f"{row['in']:.4f}", "-t", f"{dur:.4f}", "-i", str(src),
         "-filter_complex", chain + ";" + af, "-map", "[v]", "-map", "[a]", "-t", f"{dur:.6f}",
         "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-c:a", "pcm_s16le", "-ac", "2", str(dest)])
    return dest


# ---------------------------------------------------------------- captions

PUNCT = re.compile(r"[.,?!:;]$")


def caption_groups(words: list[dict], st: dict) -> list[dict]:
    """Split timed words into short caption groups; each group knows its words and when each is spoken."""
    c = st["captions"]
    groups, cur = [], []
    for w in words:
        text = re.sub(r"[^\w'\-]", "", w["word"]).upper()
        if not text:
            continue
        gap = cur and w["start"] - cur[-1]["end"] > 0.35
        too_long = cur and (len(cur) >= c["max_words"] or len(" ".join(x["text"] for x in cur + [{"text": text}])) > c["max_chars"])
        if gap or too_long:
            groups.append(cur)
            cur = []
        cur.append({"text": text, "start": w["start"], "end": w["end"]})
        if PUNCT.search(w["word"].strip()):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


# ---------------------------------------------------------------- timeline assembly

def assemble(plan: dict, transcripts: dict, st: dict) -> dict:
    """Give every plan row a record position, and map spoken words onto the episode timeline."""
    rec = 0
    rows, words = [], []
    # Caption corrections for words the transcriber misheard: [clip, word_start, new text ("" drops the word)]
    fixes = {(c, round(t, 2)): txt for c, t, txt in plan.get("caption_fixes", [])}
    for r in plan["segments"]:
        n = frames(r["out"] - r["in"])
        row = dict(r, frames=n, rec=rec)
        rows.append(row)
        if r["section"] != "scripture":
            for w in transcripts[r["clip"]]:
                if w["start"] >= r["in"] - 0.02 and w["end"] <= r["out"] + 0.05:
                    t0 = rec / float(FPS) + (w["start"] - r["in"])
                    t1 = rec / float(FPS) + (min(w["end"], r["out"]) - r["in"])
                    text = fixes.get((r["clip"], round(w["start"], 2)), w["word"])
                    if text:
                        words.append({"word": text, "start": max(t0, rec / float(FPS)), "end": t1})
        rec += n
    total = rec
    scr = [r for r in rows if r["section"] == "scripture"]
    hook = [r for r in rows if r["section"] == "hook"]
    marks = {
        "total": total,
        "hook_end": hook[-1]["rec"] + hook[-1]["frames"] if hook else 0,
        "scr_start": scr[0]["rec"] if scr else None,
        "scr_end": scr[-1]["rec"] + scr[-1]["frames"] if scr else None,
    }
    return {"rows": rows, "words": words, "marks": marks}


def overlay_states(asm: dict, plan: dict, st: dict) -> tuple[list, list]:
    """Per-frame keys for the graphics and caption tracks (identical keys share one rendered PNG)."""
    m = asm["marks"]
    total = m["total"]
    burn_n = st["transitions"]["into_scripture"]["frames"]
    half = burn_n // 2
    sc = st["scripture"]
    reveal = frames(sc["reveal"])
    pop = st["popup"]
    g = [()] * total
    for f in range(total):
        layers = []
        title_end = m["scr_start"] if m["scr_start"] is not None else m["hook_end"]
        if plan.get("hook_title") and f < title_end:
            layers.append(("title",))
        if m["scr_start"] is not None and m["scr_start"] <= f < m["scr_end"]:
            k = f - m["scr_start"]
            layers.append(("scripture", min(k, reveal) if k < reveal else reveal))
        if pop.get("enabled") and plan.get("popup", True) and m["scr_end"] is not None:
            p0 = m["scr_end"] + frames(pop["delay_after_scripture"])
            p1 = p0 + frames(pop["duration"])
            if p0 <= f < p1:
                a = min(f - p0, p1 - 1 - f, 5)
                layers.append(("popup", a))
        for peak in (m["scr_start"], m["scr_end"]):
            if peak is not None and peak - half <= f < peak - half + burn_n:
                layers.append(("burn", f - (peak - half)))
        if plan.get("end_card") and f >= total - frames(plan.get("end_card_seconds", 3.5)):
            layers.append(("endcard",))
        g[f] = tuple(layers)
    c = [()] * total
    for grp in caption_groups(asm["words"], st):
        texts = tuple(w["text"] for w in grp)
        for j, w in enumerate(grp):
            a = frames(w["start"])
            nxt = grp[j + 1]["start"] if j + 1 < len(grp) else w["end"] + 0.15
            b = frames(nxt)
            for f in range(max(a, 0), min(b, total)):
                if m["scr_start"] is not None and m["scr_start"] - half <= f < m["scr_end"] + half:
                    continue   # no captions over the scripture card or its transitions
                if plan.get("end_card") and f >= total - frames(plan.get("end_card_seconds", 3.5)):
                    continue   # the end card replaces captions
                c[f] = (texts, j)
    return g, c


def render_tracks(asm, plan, st, fonts, out: Path) -> dict:
    g, c = overlay_states(asm, plan, st)
    burn = film_burn_frames(st["transitions"]["into_scripture"]["frames"])
    sc = st["scripture"]
    reveal = frames(sc["reveal"])
    cache = {}
    title = ov.hook_title(plan["hook_title"], st, fonts) if plan.get("hook_title") else None
    card = ov.scripture_card(plan["scripture"]["text"], plan["scripture"]["ref"], st, fonts) if plan.get("scripture") else None
    popup = ov.ig_popup(st["popup"]["text"], st, fonts)
    endcard = ov.hook_title(plan["end_card"], st, fonts) if plan.get("end_card") else None
    blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    def wipe(img, k):
        """Left-to-right soft reveal of the scripture text."""
        if k >= reveal:
            return img
        x = int((k + 1) / reveal * (W + 200)) - 100
        mask = Image.linear_gradient("L").rotate(90, expand=True).resize((200, H))   # 255 -> 0 left to right
        alpha = Image.new("L", (W, H), 0)
        alpha.paste(255, (0, 0, max(x - 100, 0), H))
        if x + 100 > 0:
            alpha.paste(mask, (x - 100, 0))
        out_img = blank.copy()
        out_img.paste(img, (0, 0), Image.composite(img.getchannel("A"), Image.new("L", (W, H), 0), alpha))
        return out_img

    def draw_g(key):
        im = blank.copy()
        for layer in key:
            if layer[0] == "title":
                im.alpha_composite(title)
            elif layer[0] == "scripture":
                im.alpha_composite(wipe(card, layer[1]))
            elif layer[0] == "popup":
                a = layer[1] / 5
                p = popup.copy()
                p.putalpha(p.getchannel("A").point(lambda v: int(v * a)))
                im.alpha_composite(p)
            elif layer[0] == "endcard":
                im.alpha_composite(endcard)
            elif layer[0] == "burn":
                im.alpha_composite(burn[layer[1]])
        return im

    def draw_c(key):
        if not key:
            return blank
        return ov.caption(list(key[0]), key[1], st, fonts)

    result = {}
    for name, keys, draw in (("graphics", g, draw_g), ("captions", c, draw_c)):
        d = out / name
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        uniq = {}
        for k in keys:
            if k not in uniq:
                path = d / f"_state_{len(uniq):04d}.png"
                draw(k).save(path, compress_level=6)
                uniq[k] = path
        # A concat list for ffmpeg: each state with how long it stays on screen.
        lst = []
        prev, run_len = None, 0
        for f, k in enumerate(keys):
            if k == prev:
                run_len += 1
            else:
                if prev is not None:
                    lst.append((uniq[prev], run_len))
                prev, run_len = k, 1
        lst.append((uniq[prev], run_len))
        listing = d / "_concat.txt"
        rows = [f"file '{p.name}'\nduration {n / float(FPS):.6f}" for p, n in lst]
        listing.write_text("ffconcat version 1.0\n" + "\n".join(rows) + f"\nfile '{lst[-1][0].name}'\n")
        result[name] = {"dir": str(d), "count": len(keys), "states": len(uniq), "list": str(listing)}
    return result


def _srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def export_elements(asm, plan, st, fonts, out: Path) -> dict:
    """Every on-screen element as its own transparent PNG sequence, for Resolve: each one becomes a separate clip
    you can move, trim or delete. Also writes captions.srt (editable subtitles) as a fallback for text changes."""
    m = asm["marks"]
    total = m["total"]
    root = out / "resolve"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    blank = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    burn = film_burn_frames(st["transitions"]["into_scripture"]["frames"])
    half = len(burn) // 2
    sc = st["scripture"]
    reveal = frames(sc["reveal"])
    elements = []

    def write(kind, track, start, images):
        """images: list of (PIL image or path-key, image) per frame; identical consecutive frames are copied."""
        d = root / f"{len(elements):02d}_{kind}"
        d.mkdir(parents=True, exist_ok=True)
        cache = {}
        for f, (key, img) in enumerate(images):
            dest = d / f"{kind}_{f:05d}.png"
            if key in cache:
                shutil.copyfile(cache[key], dest)
            else:
                (img() if callable(img) else img).save(dest, compress_level=6)
                cache[key] = dest
        elements.append({"kind": kind, "track": track, "start": start, "count": len(images),
                         "pattern": str((d / f"{kind}_%05d.png").resolve())})

    title_end = m["scr_start"] if m["scr_start"] is not None else m["hook_end"]
    if plan.get("hook_title") and title_end:
        im = ov.hook_title(plan["hook_title"], st, fonts)
        write("title", 3, 0, [("t", im)] * title_end)
    if plan.get("scripture") and m["scr_start"] is not None:
        card = ov.scripture_card(plan["scripture"]["text"], plan["scripture"]["ref"], st, fonts)
        n = m["scr_end"] - m["scr_start"]
        def wiped(k, card=card):
            x = int((k + 1) / reveal * (W + 200)) - 100
            mask = Image.linear_gradient("L").rotate(90, expand=True).resize((200, H))
            alpha = Image.new("L", (W, H), 0)
            alpha.paste(255, (0, 0, max(x - 100, 0), H))
            if x + 100 > 0:
                alpha.paste(mask, (x - 100, 0))
            img = blank.copy()
            img.paste(card, (0, 0), Image.composite(card.getchannel("A"), Image.new("L", (W, H), 0), alpha))
            return img
        write("scripture", 3, m["scr_start"],
              [((k if k < reveal else "full"), (lambda k=k: wiped(k)) if k < reveal else card) for k in range(n)])
        for j, peak in enumerate((m["scr_start"], m["scr_end"])):
            s0 = max(peak - half, 0)
            write(f"burn{j + 1}", 4, s0, [(k, burn[k]) for k in range(len(burn)) if s0 + k < total])
    pop = st["popup"]
    if pop.get("enabled") and plan.get("popup", True) and m["scr_end"] is not None:
        p0 = m["scr_end"] + frames(pop["delay_after_scripture"])
        p1 = min(p0 + frames(pop["duration"]), total)
        if p0 < total:
            base = ov.ig_popup(pop["text"], st, fonts)
            def faded(a, base=base):
                im = base.copy()
                im.putalpha(im.getchannel("A").point(lambda v: int(v * a / 5)))
                return im
            write("popup", 3, p0, [(min(f - p0, p1 - 1 - f, 5), (lambda a=min(f - p0, p1 - 1 - f, 5): faded(a)))
                                   for f in range(p0, p1)])
    if plan.get("end_card"):
        n = frames(plan.get("end_card_seconds", 3.5))
        write("endcard", 3, total - n, [("e", ov.hook_title(plan["end_card"], st, fonts))] * n)
    # captions: one clip per caption group, same timing and suppression rules as the finished video
    _, cap = overlay_states(asm, plan, st)
    srt, f, idx = [], 0, 0
    while f < total:
        if not cap[f]:
            f += 1
            continue
        texts = cap[f][0]
        f1 = f
        while f1 < total and cap[f1] and cap[f1][0] == texts:
            f1 += 1
        write("caption", 5, f, [(cap[g][1], (lambda key=cap[g]: ov.caption(list(key[0]), key[1], st, fonts)))
                                for g in range(f, f1)])
        idx += 1
        srt.append(f"{idx}\n{_srt_time(f / float(FPS))} --> {_srt_time(f1 / float(FPS))}\n{' '.join(texts)}\n")
        f = f1
    (out / "captions.srt").write_text("\n".join(srt))
    return {"elements": elements, "srt": str((out / "captions.srt").resolve())}


# ---------------------------------------------------------------- final file

def finish(asm, seg_files, tracks, st, fx_dir: Path, out_file: Path, work: Path) -> Path:
    m = asm["marks"]
    concat = work / "_segments.txt"
    concat.write_text("".join(f"file '{p.resolve()}'\n" for p in seg_files))
    base = work / "_base.mov"
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-c", "copy", str(base)])
    half = st["transitions"]["into_scripture"]["frames"] // 2
    sfx = [(0.0, fx_dir / st["sfx"]["open"])]
    for peak in (m["scr_start"], m["scr_end"]):
        if peak is not None:
            sfx.append((max(peak - half, 0) / float(FPS), fx_dir / st["sfx"]["into_scripture"]))
    # Flatten each overlay track to its own alpha video first. Overlaying the still-image lists directly makes
    # ffmpeg hold seconds of frames in memory while it waits out long static states.
    track_movs = []
    for key in ("graphics", "captions"):
        mov = work / f"_{key}.mov"
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", tracks[key]["list"],
             "-vf", "fps=24000/1001,format=rgba", "-frames:v", str(m["total"]), "-c:v", "png", str(mov)])
        track_movs.append(mov)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(base),
           "-i", str(track_movs[0]), "-i", str(track_movs[1])]
    for _, p in sfx:
        cmd += ["-i", str(p)]
    gain = 10 ** (st["sfx"]["gain_db"] / 20)
    fc = ["[1:v]format=rgba[g]", "[2:v]format=rgba[c]",
          "[0:v][g]overlay=0:0:eof_action=pass[v1]", "[v1][c]overlay=0:0:eof_action=pass,format=yuv420p[v]"]
    amix = ["[0:a]"]
    for k, (t, _) in enumerate(sfx):
        ms = int(t * 1000)
        fc.append(f"[{3 + k}:a]adelay={ms}|{ms},volume={gain:.3f}[s{k}]")
        amix.append(f"[s{k}]")
    fc.append("".join(amix) + f"amix=inputs={len(amix)}:normalize=0:duration=first,loudnorm=I=-14:TP=-1.0:LRA=11[a]")
    cmd += ["-filter_complex", ";".join(fc), "-map", "[v]", "-map", "[a]",
            "-t", f"{m['total'] / float(FPS):.6f}", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart",
            str(out_file)]
    run(cmd)
    return out_file


from .plan import load_words  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--style", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--fx", required=True, help="folder with whoosh.wav and shutter.wav")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-segments", action="store_true", help="reuse already rendered segments")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text())
    style_path = Path(a.style)
    st = json.loads(style_path.read_text())
    fonts = {k: str(style_path.parent / v) for k, v in st["fonts"].items()}
    lut = style_path.parent / st["grade"]["lut"]
    out = Path(a.out)
    (out / "segments").mkdir(parents=True, exist_ok=True)
    words = load_words(Path(a.transcripts))
    asm = assemble(plan, words, st)
    print(f"Day {plan['day']}: {len(asm['rows'])} pieces, {asm['marks']['total'] / float(FPS):.1f}s")
    segs = []
    for i, row in enumerate(asm["rows"]):
        dest = out / "segments" / f"seg_{i:03d}.mov"
        if not (a.skip_segments and dest.exists()):
            render_segment(row, i, Path(a.clips), st, lut, out / "segments", opener=(i == 0))
        segs.append(dest)
        print(f"  segment {i + 1}/{len(asm['rows'])} ({row['section']}, {row['cam']})", flush=True)
    tracks = render_tracks(asm, plan, st, fonts, out)
    print(f"  overlays: {tracks['graphics']['states']} graphic states, {tracks['captions']['states']} caption states")
    name = f"JV Day {plan['day']}"
    final = finish(asm, segs, tracks, st, Path(a.fx), out / f"{name}.mp4", out)
    (out / "timeline.json").write_text(json.dumps({
        "name": name, "fps": float(FPS), "marks": asm["marks"], "rows": asm["rows"], "tracks": tracks,
        "lut": str(lut.resolve()), "segments": [str(p.resolve()) for p in segs],
        "clips": str(Path(a.clips).resolve()), "fx": str(Path(a.fx).resolve()), "style": st,
    }, indent=1))
    print("  done:", final)


if __name__ == "__main__":
    main()
