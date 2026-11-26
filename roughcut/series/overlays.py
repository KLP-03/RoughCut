"""Draw the series' on-screen text as transparent PNGs: captions, the hook title and the scripture card.

Every size, font and position comes from the style profile, so all seven days share one look.
Coordinates are for a 1080x1920 frame.
"""
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920


@lru_cache(maxsize=64)
def font(path: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(path, size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except (OSError, ValueError):
            pass
    return f


def _rgba(hexcolor: str, alpha: float = 1.0) -> tuple:
    h = hexcolor.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(round(alpha * 255)))


def _wrap(draw, words, f, max_w, tracking=0):
    lines, cur = [], []
    for w in words:
        trial = " ".join(cur + [w])
        if cur and draw.textlength(trial, font=f) + tracking * len(trial) > max_w:
            lines.append(cur)
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def _shadow(img: Image.Image, radius: float, alpha: float, offset=(0, 3)) -> Image.Image:
    a = img.getchannel("A").point(lambda v: int(v * alpha))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sh.putalpha(a.filter(ImageFilter.GaussianBlur(radius)))
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.alpha_composite(sh, offset)
    out.alpha_composite(img)
    return out


def caption(words: list[str], active: int | None, st: dict, fonts: dict) -> Image.Image:
    """One caption state: a few words in caps, the spoken word on a dark box."""
    c = st["captions"]
    f = font(fonts[c["font"]], c["size"])
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    words = [w.upper() for w in words]
    lines = _wrap(d, words, f, c["max_width"])
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * c["line_height"])
    y = c["center_y"] - lh * len(lines) / 2
    k = 0
    pad_x, pad_y = c["box_pad_x"], c["box_pad_y"]
    space = d.textlength(" ", font=f)
    text_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)
    for line in lines:
        widths = [d.textlength(w, font=f) for w in line]
        total = sum(widths) + space * (len(line) - 1)
        x = (W - total) / 2
        for w, wd in zip(line, widths):
            if active is not None and k == active:
                top = y + (asc - c["cap_height"]) - pad_y
                d.rounded_rectangle([x - pad_x, top, x + wd + pad_x, top + c["cap_height"] + 2 * pad_y],
                                    radius=c["box_radius"], fill=_rgba(c["box_color"], c["box_alpha"]))
            td.text((x, y), w, font=f, fill=_rgba(c["color"]))
            x += wd + space
            k += 1
        y += lh
    text_layer = _shadow(text_layer, c["shadow_blur"], c["shadow_alpha"])
    img.alpha_composite(text_layer)
    return img


def hook_title(text: str, st: dict, fonts: dict) -> Image.Image:
    """The hook's headline: sentence case on tight black bars, one bar per line."""
    t = st["title"]
    f = font(fonts[t["font"]], t["size"], t.get("weight"))
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lines = _wrap(d, text.split(), f, t["max_width"])
    asc, desc = f.getmetrics()
    lh = int(t["size"] * t["line_height"])
    y = t["center_y"] - lh * len(lines) / 2
    for line in lines:
        s = " ".join(line)
        wd = d.textlength(s, font=f)
        x = (W - wd) / 2
        d.rectangle([x - t["pad_x"], y, x + wd + t["pad_x"], y + lh], fill=_rgba(t["box_color"], t["box_alpha"]))
        d.text((x, y + (lh - (asc + desc)) / 2), s, font=f, fill=_rgba(t["color"]))
        y += lh
    return img


def scripture_card(text: str, ref: str, st: dict, fonts: dict) -> Image.Image:
    """Centered serif verse with curly quotes and the reference on its own line. Shrinks to fit long passages."""
    s = st["scripture"]
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    body = "“" + text.strip().strip('"“”') + "”"
    size = s["size"]
    while True:
        f = font(fonts[s["font"]], size, s.get("weight"))
        lines = _wrap(d, body.split(), f, s["max_width"])
        lh = int(size * s["line_height"])
        total = lh * (len(lines) + 1)
        if total <= s["max_height"] or size <= s["min_size"]:
            break
        size -= 2
    y = s["center_y"] - total / 2
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    for line in [" ".join(l) for l in lines] + [ref]:
        wd = ld.textlength(line, font=f)
        ld.text(((W - wd) / 2, y), line, font=f, fill=_rgba(s["color"]),
                stroke_width=s["stroke"], stroke_fill=_rgba("#000000", s["stroke_alpha"]))
        y += lh
    return _shadow(layer, s["shadow_blur"], s["shadow_alpha"], (0, 2))


def ig_popup(text: str, st: dict, fonts: dict) -> Image.Image:
    """Small pill near the top pointing viewers to the devotional link in the bio."""
    p = st["popup"]
    f = font(fonts[p["font"]], p["size"], p.get("weight"))
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    wd = d.textlength(text, font=f)
    asc, desc = f.getmetrics()
    h = asc + desc + 2 * p["pad_y"]
    x0 = (W - wd) / 2 - p["pad_x"]
    y0 = p["center_y"] - h / 2
    d.rounded_rectangle([x0, y0, x0 + wd + 2 * p["pad_x"], y0 + h], radius=h / 2,
                        fill=_rgba(p["box_color"], p["box_alpha"]))
    d.text(((W - wd) / 2, y0 + p["pad_y"]), text, font=f, fill=_rgba(p["color"]))
    return _shadow(img, 10, 0.35)


def save(img: Image.Image, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, optimize=True)
    return path
