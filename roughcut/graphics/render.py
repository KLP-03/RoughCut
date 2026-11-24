"""Turn edit-list rows into HyperFrames compositions and render each as its own ProRes 4444 clip with alpha.

Unchanged rows are skipped (a hash of the page is stored next to each render), so fixing one typo re-renders one graphic.
"""
import hashlib
import html
import json
import os
import shutil
import subprocess
from pathlib import Path

from .editlist import split_items
from .profile import font_files
from .timecode import tc_to_sec

HERE = Path(__file__).parent
TEMPLATES = HERE / "templates"
REPO_GRAPHICS = HERE.parents[1] / "graphics"     # repo/graphics: local node install (hyperframes, gsap)

TEMPLATE_FOR = {
    "lower_third": "lower_third", "chip": "lower_third", "callout": "callout", "statement": "statement",
    "section_break": "section_break", "bullets": "list", "preview": "list", "recap": "list",
    "assignment": "list", "list_side": "list_side", "placeholder": "placeholder", "snake": "snake",
}


def _fill(text: str, values: dict) -> str:
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


def _esc(s: str) -> str:
    """Escape user text; *word* becomes a highlighted word; \\n or a literal newline breaks the line."""
    out = html.escape(s or "").replace("\\n", "<br>").replace("\n", "<br>")
    parts = out.split("*")
    return "".join(f'<span class="hl">{p}</span>' if i % 2 else p for i, p in enumerate(parts))


def _font_faces(p: dict) -> str:
    rows = []
    for f in p["fonts"].get("files", []):
        rows.append(f'      @font-face {{ font-family: "{f["family"]}"; font-weight: {f["weight"]}; '
                    f'font-style: {f.get("style", "normal")}; src: url("assets/fonts/{Path(f["file"]).name}") format("woff2"); }}')
    return "\n".join(rows)


def page_for(row: dict, p: dict) -> tuple[str, list[Path]]:
    """Return (index.html, extra asset files) for one row."""
    kind = row["type"]
    tpl = (TEMPLATES / f"{TEMPLATE_FOR[kind]}.html").read_text()
    css = tpl.split("<!--CSS-->")[1].split("<!--BODY-->")[0]
    body = tpl.split("<!--BODY-->")[1].split("<!--SCRIPT-->")[0]
    script = tpl.split("<!--SCRIPT-->")[1]
    c, t, lay, a = p["colors"], p["type"], p["layout"], p["animation"]
    start = tc_to_sec(row["start"])
    dur = round(tc_to_sec(row["end"]) - start, 3)
    side = row["side"] or lay.get("default_side", "left")
    scrim_key = {"chip": "lower_third", "list_side": "callout", "preview": "bullets", "recap": "bullets",
                 "assignment": "bullets"}.get(kind, kind)
    alpha = p["scrims"].get(scrim_key, 0.8)
    items = split_items(row["items"]) if kind != "section_break" else []
    reveals = [round(tc_to_sec(x) - start, 3) for x in split_items(row["reveals"])]
    if len(reveals) < len(items):  # missing reveal times: stagger the rest in quickly
        base = reveals[-1] if reveals else 1.0
        reveals += [round(base + 0.35 * (i + 1), 3) for i in range(len(items) - len(reveals))]
    extra = []

    local = dict(t)
    local.update({
        "scrim_alpha": alpha, "scrim_half": round(alpha * 0.7, 2), "side": side,
        "scrim_dir": "90deg" if side == "left" else "270deg",
        "rule_align": "" if side == "left" else "margin-left: auto;",
        "row_dir": "" if side == "left" else "flex-direction: row-reverse;",
        "accent_size": int(t.get("callout_size", 64) * 0.62),
        "rule_css": ", ".join(c["rule"]), "bg0": c["section_bg"][0], "bg3": c["section_bg"][-1],
        "kicker": _esc(row["kicker"]), "text": _esc(row["text"]), "subtext": _esc(row["subtext"]),
    })
    if kind == "chip":  # small series label: title large, "2 of 4" style label under it
        local.update({"lower_name_size": 64, "lower_title_size": 26, "subtext": _esc(row["kicker"] or row["subtext"])})
    if kind in ("bullets", "preview", "recap", "assignment"):
        style = {"bullets": (c["accent"], 44, 12), "preview": (c["text"], 40, 12),
                 "recap": (c["text"], 34, 12), "assignment": (c["text"], 38, 12)}[kind]
        local.update({"item_color": style[0], "item_size": style[1], "item_pad": style[2]})
        rows_html = []
        for i, s in enumerate(items):
            lab, _, txt = s.partition("::") if "::" in s else ("", "", s)
            lab_html = f'<span class="lab">{_esc(lab.strip())}</span>' if lab.strip() else ""
            num = "" if kind == "recap" else f'<span class="n">{i + 1:02d}</span>'
            rows_html.append(f'          <div class="item" id="item{i}">{num}<span class="t">{lab_html}{_esc(txt.strip())}</span></div>')
        local["ITEMS"] = "\n".join(rows_html)
    focus = None
    if kind == "list_side":
        # "Label :: text" items get a small label above and no numbers (half-screen recap).
        # One item starting with ">" is pulled out of the list later: the first reveal after the items is
        # when it is pulled out, the next is when the definition (subtext) appears beside it.
        labelled = any("::" in s for s in items)
        rows_html = []
        for i, s in enumerate(items):
            if s.startswith(">"):
                focus, s = i, s[1:].strip()
            lab, _, txt = s.partition("::") if "::" in s else ("", "", s)
            lab_html = f'<span class="lab">{_esc(lab.strip())}</span>' if lab.strip() else ""
            num = "" if labelled else f'<span class="n">{i + 1:02d}</span>'
            dfn = f'<span class="def">{_esc(row["subtext"])}</span>' if i == focus and row["subtext"] else ""
            rows_html.append(f'          <div class="item{" labelled" if labelled else ""}" id="item{i}">{num}'
                             f'<span class="t">{lab_html}{_esc(txt.strip())}{dfn}</span></div>')
        local["ITEMS"] = "\n".join(rows_html)
    snake = {}
    if kind == "snake":  # winding path of numbered items (e.g. the 14 dimensions): rows of items joined by half-turns
        pal = c.get("snake", ["#FF4FD8", "#D946EF", "#6D28D9", "#6366F1", "#22D3EE"])
        nrow = max(len(items) - 2, 3)
        counts = [nrow // 3 + (1 if k < nrow % 3 else 0) for k in range(3)]
        x0, x1, r, ys = 330, 1590, 115, (340, 570, 800)
        local["PATH"] = (f"M{x0},{ys[0]} H{x1} A{r},{r} 0 0 1 {x1},{ys[1]} H{x0} A{r},{r} 0 0 0 {x0},{ys[2]} H{x1}")
        local["SEGMENTS"] = "\n".join(
            f'          <path id="seg{i}" d="{local["PATH"]}" fill="none" stroke="{pal[i % len(pal)]}" stroke-width="124" '
            f'stroke-dasharray="0 1 0 99999"/>' for i in range(len(items)))
        local["CAP_A"], local["CAP_B"] = pal[0], pal[(len(items) - 1) % len(pal)]
        local["LABELS"] = "\n".join(
            f'        <div class="lab" id="lab{i}">{_esc(s)}</div><div class="num" id="num{i}">{i + 1:02d}</div>'
            for i, s in enumerate(items))
        snake = {"row_len": x1 - x0, "radius": r,
                 "pieces": [{"count": counts[0]}, {"count": 1, "curve": 1}, {"count": counts[1]}, {"count": 1, "curve": 1},
                            {"count": counts[2]}],
                 "side_of": {}}
        img = c.get("section_image")
        if img and (p["_dir"] / img).exists():
            extra.append((p["_dir"] / img, "section_bg.png"))
    if kind == "section_break":
        cur, _, tot = (row["items"] or "0/0").partition("/")
        cur, tot = int(cur or 0), int(tot or 0)
        local["SEGMENTS"] = "".join(
            f'<div class="seg{" done" if i < cur else ""}{" now" if i == cur else ""}"></div>' for i in range(tot)) if tot > 1 else ""
        img = c.get("section_image")
        if img and (p["_dir"] / img).exists():
            extra.append((p["_dir"] / img, "section_bg.png"))

    values = {
        "W": p["video"]["width"], "H": p["video"]["height"], "DUR": dur,
        "text_color": c["text"], "accent": c["accent"], "accent_2": c["accent_2"], "scrim": c["scrim"],
        "accent_light": c.get("accent_light", c["accent"]), "label": c.get("label_on_footage", c["text"]),
        "rule_css": ", ".join(c["rule"]), "heading": p["fonts"]["heading"], "body": p["fonts"]["body"],
        "safe_x": lay.get("safe_x", 144), "safe_y": lay.get("safe_y", 108),
        "kicker_tracking": t.get("kicker_tracking", 0.32), "heading_tracking": t.get("heading_tracking", 0.14),
        "FONT_FACES": _font_faces(p),
    }
    css, body = _fill(css, {**values, **local}), _fill(body, local)
    anim = {k: a.get(k, d) for k, d in (("in", 0.6), ("out", 0.45), ("ease_in", "power3.out"),
                                        ("ease_out", "power2.in"), ("stagger", 0.12), ("rise", 14))}
    n = len(items)
    data = {"duration": dur, "reveals": reveals[:n] if kind == "list_side" else reveals,
            "lit": c.get("accent_light", c["accent"]), "plain": c["text"],
            "focus": focus, "focus_at": reveals[n] if focus is not None and len(reveals) > n else None,
            "def_at": reveals[n + 1] if focus is not None and len(reveals) > n + 1 else None, **snake}
    page = _fill((TEMPLATES / "_base.html").read_text(), {
        **values, "CSS": css, "BODY": body, "SCRIPT": script, "DATA": json.dumps(data), "ANIM": json.dumps(anim)})
    return page, extra


def hyperframes_bin() -> str:
    b = os.environ.get("HF_BIN") or str(REPO_GRAPHICS / "node_modules" / ".bin" / "hyperframes")
    if not Path(b).exists():
        raise SystemExit(f"HyperFrames not found at {b}. Run: cd graphics && npm install")
    return b


def gsap_js() -> Path:
    g = Path(os.environ.get("GSAP_JS") or REPO_GRAPHICS / "node_modules" / "gsap" / "dist" / "gsap.min.js")
    if not g.exists():
        raise SystemExit(f"GSAP not found at {g}. Run: cd graphics && npm install")
    return g


def build(row: dict, p: dict, comp_dir: Path) -> str:
    """Write one composition folder; return a hash of everything that affects the render."""
    page, extra = page_for(row, p)
    if comp_dir.exists():
        shutil.rmtree(comp_dir)
    (comp_dir / "assets" / "fonts").mkdir(parents=True)
    (comp_dir / "assets" / "js").mkdir(parents=True)
    shutil.copy(gsap_js(), comp_dir / "assets" / "js" / "gsap.min.js")
    for f in font_files(p):
        shutil.copy(f, comp_dir / "assets" / "fonts")
    h = hashlib.sha256(page.encode())
    for src, name in extra:
        shutil.copy(src, comp_dir / "assets" / name)
        h.update(Path(src).read_bytes())
    (comp_dir / "index.html").write_text(page)
    return h.hexdigest()[:16]


def render_rows(rows: list[dict], p: dict, out_dir: Path, only: set | None = None, fps: str | None = None) -> list[Path]:
    """Render every included, renderable row. Returns the clip paths in edit-list order."""
    out_dir = Path(out_dir).resolve()
    comps, renders = out_dir / "comps", out_dir / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HYPERFRAMES_NO_TELEMETRY="1", DO_NOT_TRACK="1")
    done = []
    todo = [r for r in rows if r["include"] and r["type"] in TEMPLATE_FOR and (not only or r["id"] in only)]
    for n, r in enumerate(todo, 1):
        clip = renders / f"{r['id']}_{r['type']}.mov"
        key = build(r, p, comps / r["id"])
        keyfile = clip.with_suffix(".key")
        if clip.exists() and keyfile.exists() and keyfile.read_text() == key:
            print(f"[{n}/{len(todo)}] {r['id']} {r['type']}: unchanged, skipping")
            done.append(clip)
            continue
        print(f"[{n}/{len(todo)}] {r['id']} {r['type']}: rendering")
        cmd = [hyperframes_bin(), "render", "--format", "mov", "--fps", fps or p["video"]["fps"],
               "--quality", "delivery", "-o", str(clip)]
        res = subprocess.run(cmd, cwd=comps / r["id"], env=env, capture_output=True, text=True)
        if res.returncode != 0 or not clip.exists():
            print(res.stdout[-1500:], res.stderr[-1500:])
            raise SystemExit(f"Render failed for {r['id']}")
        keyfile.write_text(key)
        done.append(clip)
    return done
