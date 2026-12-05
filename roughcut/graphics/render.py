"""Turn edit-list rows into HyperFrames compositions and render each as its own ProRes 4444 clip with alpha.

Unchanged rows are skipped (a hash of the page is stored next to each render), so fixing one typo re-renders one graphic.
"""
import hashlib
import re
import html
import json
import os
import shutil
import subprocess
from pathlib import Path

from .editlist import options as row_options, split_items
from .profile import font_files
from .timecode import tc_to_sec

HERE = Path(__file__).parent
TEMPLATES = HERE / "templates"
REPO_GRAPHICS = HERE.parents[1] / "graphics"     # repo/graphics: local node install (hyperframes, gsap)

TEMPLATE_FOR = {
    "lower_third": "lower_third", "chip": "lower_third", "callout": "callout", "statement": "statement",
    "section_break": "section_break", "bullets": "list", "preview": "list", "recap": "list",
    "assignment": "list", "list_side": "list_side", "placeholder": "placeholder", "snake": "snake",
    "panel": "panel", "lower_icon": "lower_icon", "snake_bar": "snake_bar",
}
ICONS = HERE / "icons" / "outline"     # Tabler icons (MIT), outline style


def icon_svg(name: str) -> str:
    """Inline SVG for an icon name (e.g. "map-pin"); empty if the name is unknown."""
    name = (name or "").strip()
    f = (HERE / "icons" / "shapes" / f"{name[6:]}.svg") if name.startswith("shape:") else ICONS / f"{name}.svg"
    if not name or not f.exists():
        return ""
    svg = f.read_text()
    return svg[svg.index("<svg"):].replace("\n", " ")


def logo_file(opts: dict, icon: str):
    """Approved logo file for an icon name (options logos=FOLDER, file named after the symbol), or None."""
    if not opts.get("logos"):
        return None
    d, stem = Path(opts["logos"]).expanduser(), (icon[6:] if icon.startswith("shape:") else icon)
    return next((d / f"{stem}{e}" for e in (".svg", ".png", ".jpg", ".jpeg") if (d / f"{stem}{e}").exists()), None)


def badge_inner(opts: dict, icon: str, i: int, extra: list) -> tuple[str, bool]:
    """Inside of an icon badge: the approved logo as a one-colour white mark if there is one, else the icon."""
    logo = logo_file(opts, icon)
    if not logo:
        return icon_svg(icon), False
    extra.append((logo, f"logo_{i}{logo.suffix}"))
    flat = "flat" if logo.suffix.lower() in (".jpg", ".jpeg") else ""
    return f'<img class="logo {flat}" src="assets/logo_{i}{logo.suffix}">', True


def split_item(s: str):
    """One list item: "Label :: text ~ sub-line @icon" -> (label, text, sub, icon). Every part but text is optional."""
    s, icon = (s.rsplit("@", 1) + [""])[:2] if " @" in s or s.startswith("@") else (s, "")
    lab, _, s = s.partition("::") if "::" in s else ("", "", s)
    txt, _, sub = s.partition(" ~ ")
    return lab.strip(), txt.strip(), sub.strip(), icon.strip()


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
    opts_b = row_options(row)
    if kind in ("bullets", "preview", "recap", "assignment"):
        style = {"bullets": (c["accent"], 44, 12), "preview": (c["text"], 40, 12),
                 "recap": (c["text"], 34, 12), "assignment": (c["text"], 38, 12)}[kind]
        local.update({"item_color": style[0], "item_size": style[1], "item_pad": style[2]})
        rows_html = []
        for i, s in enumerate(items):
            lab, _, txt = s.partition("::") if "::" in s else ("", "", s)
            lab_html = f'<span class="lab">{_esc(lab.strip())}</span>' if lab.strip() else ""
            num = "" if (kind == "recap" or (kind != "preview" and opts_b.get("nums", "on").lower() in ("off", "no", "0"))) else f'<span class="n">{i + int(opts_b.get("start", 1) or 1):02d}</span>'
            rows_html.append(f'          <div class="item" id="item{i}">{num}<span class="t">{lab_html}{_esc(txt.strip())}</span></div>')
        local["ITEMS"] = "\n".join(rows_html)
    focus = None
    opts = row_options(row)
    start_n = int(opts.get("start", 1) or 1)
    nums_on = opts.get("nums", "on").lower() not in ("off", "no", "0")
    if kind == "list_side":
        # "Label :: text" items get a small label above and no numbers (half-screen recap).
        # "text ~ sub-line" adds a smaller line under the item. options: start=N continues numbering, nums=off hides it,
        # window=N keeps only the newest N items on screen (older ones scroll away).
        # One item starting with ">" is pulled out of the list later: the first reveal after the items is
        # when it is pulled out, the next is when the definition (subtext) appears beside it.
        labelled = any("::" in s for s in items)
        rows_html = []
        for i, s in enumerate(items):
            if s.startswith(">"):
                focus, s = i, s[1:].strip()
            lab, txt, sub, _ = split_item(s)
            lab_html = f'<span class="lab">{_esc(lab)}</span>' if lab else ""
            sub_html = f'<span class="sub">{_esc(sub)}</span>' if sub else ""
            num = "" if (labelled or not nums_on) else f'<span class="n">{i + start_n:02d}</span>'
            dfn = f'<span class="def">{_esc(row["subtext"])}</span>' if i == focus and row["subtext"] else ""
            rows_html.append(f'          <div class="item{" labelled" if labelled else ""}" id="item{i}">{num}'
                             f'<span class="t">{lab_html}{_esc(txt)}{sub_html}{dfn}</span></div>')
        local["ITEMS"] = "\n".join(rows_html)
    def_at = None
    if kind == "panel":
        # Opaque half screen (Resolve moves her video right). If there is one more reveal than items, the first one is
        # when the definition (subtext) appears; otherwise it appears right after the title.
        if len(split_items(row["reveals"])) > len(items):
            def_at, reveals = reveals[0], reveals[1:]
        else:
            def_at = 0.8
        if len(reveals) < len(items):
            base = reveals[-1] if reveals else def_at + 1.0
            reveals += [round(base + 0.35 * (i + 1), 3) for i in range(len(items) - len(reveals))]
        rows_html = []
        for i, s in enumerate(items):
            lab, txt, sub, ic = split_item(s)
            sub_html = f'<span class="sub">{_esc(sub)}</span>' if sub else ""
            lab_html = f'<span class="lab" style="display:block;font-family:var(--body);font-size:13px;letter-spacing:0.22em;text-transform:uppercase;color:var(--accent2)">{_esc(lab)}</span>' if lab else ""
            lead = (f'<span class="ic">{icon_svg(ic)}</span>' if ic and icon_svg(ic) else
                    f'<span class="n">{i + start_n:02d}</span>' if nums_on else '<span class="dot"></span>')
            rows_html.append(f'            <div class="item" id="item{i}">{lead}<span class="t">{lab_html}{_esc(txt)}{sub_html}</span></div>')
        local["ITEMS"] = "\n".join(rows_html)
        if opts.get("style") == "cluster":
            # Symbols only (Mod 5 intro idea) in the house style: title on the dark pane, then a grid of ringed badges
            # that pop in on their words.
            glyphs = []
            for i, s in enumerate(items):
                inner, is_logo = badge_inner(opts, split_item(s)[3], i, extra)
                glyphs.append(f'              <div class="glyph{" logo" if is_logo else ""}" id="item{i}">{inner}</div>')
            local["ITEMS"] = '            <div id="glyphs">\n' + "\n".join(glyphs) + "\n            </div>"
        img = opts.get("image", "")
        local["IMG"] = ""
        if img:
            ip = Path(img).expanduser()
            if ip.exists():
                extra.append((ip, "panel_image" + ip.suffix))
                local["IMG"] = f'            <img id="img" src="assets/panel_image{ip.suffix}">'
        local.update({"pane_class": "cluster" if opts.get("style") == "cluster" else "",
                      "panel_w": int(opts.get("width", 940)), "title_size": 54 if len(row["text"]) < 28 else 44,
                      "item_size": 30 if len(items) <= 5 else 26, "list_label": _esc(opts.get("label", ""))})
    if kind == "lower_icon":
        # One item: icon badge + kicker + text + subtext (icon from options icon=NAME).
        # Several items ("Thumb-print @fingerprint | ..."): a row of icon chips that pop in on their reveals.
        if len(items) > 1:
            chips = []
            for i, s in enumerate(items):
                _, txt, _, ic = split_item(s)
                inner, _ = badge_inner(opts, ic, i, extra)
                label = "" if opts.get("labels") == "off" else f'<div class="t shadow">{_esc(txt)}</div>'
                chips.append(f'          <div class="chip" id="chip{i}"><div class="badge">{inner}</div>{label}</div>')
            rk = " · ".join(x for x in (_esc(row["kicker"]), _esc(row["text"])) if x)
            if opts.get("scroll"):
                # Banner: the badges scroll right to left along the bottom on a loop, entering on her first word.
                local["BODY_INNER"] = (f'        <div id="band"></div>\n        <div id="rk" class="kicker shadow">{rk}</div>\n'
                                       f'        <div id="ticker"><div id="track"><div class="set" id="set0">\n' + "\n".join(chips)
                                       + "\n        </div></div></div>")
            else:
                local["BODY_INNER"] = (f'        <div id="rk" class="kicker shadow">{rk}</div>\n'
                                       f'        <div id="row">\n' + "\n".join(chips) + "\n        </div>")
        else:
            local["BODY_INNER"] = (f'        <div id="lt"><div class="badge">{icon_svg(opts.get("icon", ""))}</div><div id="txt">'
                                   f'<div id="k" class="kicker shadow">{_esc(row["kicker"])}</div>'
                                   f'<div id="name" class="shadow">{_esc(row["text"])}</div>'
                                   f'<div id="sub" class="shadow">{_esc(row["subtext"])}</div></div></div>')
        local["name_size"] = 46 if len(row["text"]) < 40 else 38
    if kind == "snake_bar":
        pal = c.get("snake", ["#FF4FD8", "#D946EF", "#6D28D9", "#6366F1", "#22D3EE"])
        local["SEGS"] = "\n".join(
            f'          <div class="seg" id="seg{i}"><div class="fill" style="background:{pal[i % len(pal)]}"></div>'
            f'<div class="num">{i + start_n:02d}</div></div>' for i in range(len(items)))
        local["CURS"] = "\n".join(
            f'        <div class="cur shadow" id="cur{i}"><span class="n">{i + start_n:02d}</span>{_esc(split_item(s)[1])}</div>'
            for i, s in enumerate(items))
    snake = {}
    if kind == "snake":  # winding path of numbered items (e.g. the 14 dimensions): rows of items joined by half-turns
        pal = c.get("snake", ["#FF4FD8", "#D946EF", "#6D28D9", "#6366F1", "#22D3EE"])
        n_it = len(items)
        R = 3 if n_it <= 16 else (4 if n_it <= 24 else 5)          # rows: long sets get more rows so each item has room
        nrow = max(n_it - (R - 1), R)
        counts = [nrow // R + (1 if k < nrow % R else 0) for k in range(R)]
        x0, x1 = 330, 1590
        ys = (340, 570, 800) if R == 3 else tuple(round(320 + k * (580 / (R - 1))) for k in range(R))
        r = (ys[1] - ys[0]) / 2
        stroke = min(124, round(2 * r * 0.8))
        path = f"M{x0},{ys[0]} H{x1}"
        for k in range(1, R):
            right = k % 2 == 1
            path += f" A{r},{r} 0 0 {1 if right else 0} {x1 if right else x0},{ys[k]} H{x0 if right else x1}"
        local["PATH"] = path
        local["STROKE"] = stroke
        local["CAP_R"] = stroke // 2
        local["SEGMENTS"] = "\n".join(
            f'          <path id="seg{i}" d="{local["PATH"]}" fill="none" stroke="{pal[i % len(pal)]}" stroke-width="{stroke}" '
            f'stroke-dasharray="0 1 0 99999"/>' for i in range(len(items)))
        local["CAP_A"], local["CAP_B"] = pal[0], pal[(len(items) - 1) % len(pal)]
        local["LABELS"] = "\n".join(
            f'        <div class="lab" id="lab{i}">{_esc(s)}</div><div class="num" id="num{i}">{i + start_n:02d}</div>'
            for i, s in enumerate(items))
        pieces = []
        for k in range(R):
            pieces.append({"count": counts[k]})
            if k < R - 1:
                pieces.append({"count": 1, "curve": 1})
        snake = {"row_len": x1 - x0, "radius": r, "stroke": stroke, "pieces": pieces, "side_of": {}}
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
    data = {"duration": dur, "reveals": reveals[:n] if kind in ("list_side", "panel") else reveals,
            "lit": c.get("accent_light", c["accent"]), "plain": c["text"],
            "focus": focus, "focus_at": reveals[n] if focus is not None and len(reveals) > n else None,
            "def_at": (def_at if kind == "panel" else reveals[n + 1] if focus is not None and len(reveals) > n + 1 else None),
            "row": kind == "lower_icon" and n > 1,
            "join_prev": "prev" in opts.get("join", ""), "join_next": "next" in opts.get("join", ""), "window": int(opts.get("window", 0) or 0), "cluster": opts.get("style") == "cluster",
            "scroll": bool(opts.get("scroll")), "speed": float(opts.get("speed", 170) or 170), **snake}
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


def seq_dir(renders: Path, r: dict) -> Path:
    """Folder holding one graphic's PNG sequence (RGBA frames, straight alpha)."""
    return Path(renders) / f"{r['id']}_{r['type']}"


def seq_info(d: Path):
    """(printf pattern, first index, last index, count) for a PNG sequence folder, or None if it has no frames."""
    d = Path(d)
    if not d.is_dir():
        return None
    nums, pat = [], None
    for f in d.iterdir():
        m = re.match(r"^(.*?)(\d+)\.png$", f.name)
        if m and not f.name.startswith("._"):
            nums.append(int(m.group(2)))
            pat = pat or (str(d / m.group(1)) + f"%0{len(m.group(2))}d.png")
    if not nums:
        return None
    return pat, min(nums), max(nums), len(nums)


def render_rows(rows: list[dict], p: dict, out_dir: Path, only: set | None = None, fps: str | None = None,
                mov: bool = False) -> list[Path]:
    """Render every included, renderable row. Each graphic is a PNG sequence folder (RGBA): James's Resolve does not keep alpha from .mov. Returns the folders in edit-list order."""
    out_dir = Path(out_dir).resolve()
    comps, renders = out_dir / "comps", out_dir / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HYPERFRAMES_NO_TELEMETRY="1", DO_NOT_TRACK="1")
    done = []
    todo = [r for r in rows if r["include"] and r["type"] in TEMPLATE_FOR and (not only or r["id"] in only)]
    for n, r in enumerate(todo, 1):
        clip = renders / f"{r['id']}_{r['type']}.mov" if mov else seq_dir(renders, r)
        key = build(r, p, comps / r["id"])
        keyfile = clip.with_suffix(".key") if not mov else clip.with_suffix(".movkey")
        have = clip.exists() if mov else seq_info(clip)
        if have and keyfile.exists() and keyfile.read_text() == key:
            print(f"[{n}/{len(todo)}] {r['id']} {r['type']}: unchanged, skipping")
            done.append(clip)
            continue
        print(f"[{n}/{len(todo)}] {r['id']} {r['type']}: rendering {'mov' if mov else 'PNG sequence'}")
        if clip.exists() and not mov:
            shutil.rmtree(clip)
        cmd = [hyperframes_bin(), "render", "--format", "mov" if mov else "png-sequence", "--fps", fps or p["video"]["fps"],
               "--quality", "delivery", "-o", str(clip)]
        res = subprocess.run(cmd, cwd=comps / r["id"], env=env, capture_output=True, text=True)
        if res.returncode != 0 or not (clip.exists() if mov else seq_info(clip)):
            print(res.stdout[-1500:], res.stderr[-1500:])
            raise SystemExit(f"Render failed for {r['id']}")
        keyfile.write_text(key)
        done.append(clip)
    return done
