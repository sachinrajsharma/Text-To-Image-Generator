"""Procedural renderer: pure Pillow, CPU only, a couple of seconds per image.

This is a design generator, not a diffusion model. It turns the *same*
parameters the prompt engine uses (palette, style, composition, lighting,
texture, mood, aspect ratio) into finished artwork, so the self-learning loop
works with zero downloads. For photographic subjects use the diffusers backend.
"""
from __future__ import annotations

import colorsys
import hashlib
import math
import random

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps

SUPERSAMPLE = 2
MAX_PIXELS = 2600 * 1500  # supersampled canvas cap, keeps RAM under ~100 MB


def _hex(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# [dark, mid, mid2, accent, light]
PALETTES = {
    "monochromatic_slate_blue": ["#1b2433", "#34476b", "#5b7aa8", "#8fb0dc", "#e6eef9"],
    "corporate_navy_and_white": ["#0a1f44", "#14397a", "#2d6cdf", "#7fb0ff", "#f5f8ff"],
    "warm_terracotta_and_cream": ["#4a2417", "#b5563a", "#d98a62", "#f0c9a2", "#fbf3e4"],
    "emerald_green_and_gold": ["#06281f", "#0d6b4f", "#1fa774", "#d9b13b", "#fbf6dc"],
    "pastel_peach_and_mint": ["#6a7f78", "#9fd8c3", "#c7efe0", "#ffc9b0", "#fff4ec"],
    "high_contrast_black_and_white": ["#050505", "#2a2a2a", "#808080", "#d8d8d8", "#ffffff"],
    "duotone_indigo_and_amber": ["#1a1450", "#3a2fa0", "#6f5fe0", "#ffb52e", "#fff1cc"],
    "earthy_olive_and_sand": ["#2b2e14", "#6b7332", "#a3a85a", "#d4bf8a", "#f4ecd6"],
    "deep_charcoal_and_electric_cyan": ["#0d0f14", "#1d232f", "#2b3447", "#19e0f0", "#d6fbff"],
    "soft_lavender_and_silver": ["#3b3556", "#8f84c9", "#c3b9ee", "#c9ccd6", "#f6f4ff"],
    "vibrant_coral_and_teal": ["#073a40", "#0e8a8f", "#2bc4bf", "#ff6f59", "#fff0ea"],
    "muted_nordic_neutrals": ["#3b3d3f", "#7b7d7a", "#b9b6ad", "#d9d5cb", "#f4f2ec"],
    "luxury_obsidian_and_champagne": ["#08080a", "#1c1b20", "#3a3640", "#d7bd8a", "#f7ead0"],
    "academic_burgundy_and_ivory": ["#3a0f1b", "#7a1f35", "#a8485c", "#d8b98a", "#faf3e3"],
    "sunset_gradient_orange_purple": ["#2a0f4a", "#7a2a9a", "#d6456f", "#ff8a3d", "#ffe2b8"],
    "clean_clinical_white_and_sky_blue": ["#3d6c8f", "#79b9e6", "#b5dcf5", "#e5f3fc", "#ffffff"],
    "retro_mustard_and_burnt_orange": ["#3a2208", "#a8470f", "#d97a1c", "#e8b923", "#f6e8c3"],
    "forest_pine_and_warm_wood": ["#0f2a1c", "#25603d", "#4f8a5b", "#a8743f", "#efe0c4"],
    "royal_violet_and_magenta": ["#1e0b3d", "#5a1fa8", "#9a34d6", "#e0399b", "#fde4f4"],
    "sepia_vintage_paper": ["#2b1d10", "#6b4a2b", "#a37b4f", "#d3b88c", "#f3e6cc"],
}


def palette_for(name: str) -> list:
    if name in PALETTES:
        return [_hex(c) for c in PALETTES[name]]
    # Unknown (user edited) palette name: derive a stable harmonious palette.
    h = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)
    base = (h % 360) / 360.0
    out = []
    for i, (s, v) in enumerate([(0.55, 0.18), (0.6, 0.4), (0.5, 0.65), (0.75, 0.95), (0.08, 0.97)]):
        hue = (base + (0.08 if i == 3 else 0.0)) % 1.0
        out.append(tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, s, v)))
    return out


HARMONY_OFFSETS = {   # hue offsets (degrees) for [mid, mid2, accent]
    "monochrome": (0, 0, 0), "analogous": (-25, 25, 50), "complementary": (0, 15, 180),
    "split_complementary": (150, 210, 180), "triadic": (120, 240, 120), "tetradic": (90, 180, 270),
    "warm_cool_contrast": (-20, 180, 160), "accent_on_neutral": (0, 0, 180),
}
TONES = {"pastel": (0.42, 1.0), "muted": (0.5, 0.85), "vivid": (0.95, 1.0), "deep": (0.85, 0.72),
         "earthy": (0.55, 0.78), "bright": (0.8, 1.05)}


def generated_palette(hue: int, harmony: str, tone: str) -> list:
    """Colour-theory palette: [dark, mid, mid2, accent, light]. 24 hues x 8 harmonies x 6 tones."""
    sm, vm = TONES.get(tone, (0.8, 1.0))
    o1, o2, o3 = HARMONY_OFFSETS.get(harmony, (0, 0, 180))
    hsv = lambda dh, s, v: tuple(int(255 * c) for c in colorsys.hsv_to_rgb(((hue + dh) % 360) / 360.0,
                                                                          min(1, max(0, s * sm)), min(1, max(0, v * vm))))
    neutral = harmony == "accent_on_neutral"
    mid_s = 0.12 if neutral else 0.8
    return [hsv(0, 0.9 if not neutral else 0.15, 0.2), hsv(o1, mid_s, 0.55), hsv(o2, mid_s * 0.85, 0.82),
            hsv(o3, 1.0, 1.0), hsv(0, 0.1, 0.98)]


def palette_from_values(values: dict) -> list:
    name = values["color_palette"]
    if name == "custom_generated" and "palette_hue" in values:
        return generated_palette(int(values["palette_hue"].split("_")[-1]),
                                 values.get("palette_harmony", "analogous"), values.get("palette_tone", "vivid"))
    return palette_for(name)


DETAIL = {"minimal": 0.45, "light": 0.75, "balanced": 1.0, "rich": 1.3, "intricate": 1.6}
CONTRAST = {"soft": 0.85, "gentle": 0.95, "natural": 1.0, "punchy": 1.15, "dramatic": 1.3}
GRAIN_ADD = {"no": None, "fine": 0.03, "film": 0.06, "coarse": 0.12}


def _first_word(v: str, table: dict, default: float):
    return table.get(v.split("_")[0], default) if v else default


def _symmetrize(img: Image.Image, mode: str) -> None:
    w, h = img.size
    if mode == "mirror_horizontal":
        img.paste(ImageOps.mirror(img.crop((0, 0, w // 2, h))), (w - w // 2, 0))
    elif mode == "mirror_vertical":
        img.paste(ImageOps.flip(img.crop((0, 0, w, h // 2))), (0, h - h // 2))
    elif mode == "quad_kaleidoscope":
        q = img.crop((0, 0, w // 2, h // 2))
        img.paste(ImageOps.mirror(q), (w - w // 2, 0))
        img.paste(ImageOps.flip(q), (0, h - h // 2))
        img.paste(ImageOps.flip(ImageOps.mirror(q)), (w - w // 2, h - h // 2))


def style_family(style: str, domain: str) -> str:
    s, d = style, domain
    if "pixel" in s:
        return "pixel"
    if any(k in s for k in ("glass", "neumorph", "brutalist")):
        return "ui"
    if any(k in s for k in ("blueprint", "line_art", "sketch", "etching")):
        return "lines"
    if "isometric" in s:
        return "iso"
    if any(k in s for k in ("watercolor", "gouache", "oil", "matte_painting", "ukiyo", "risograph", "papercut")):
        return "organic"
    if any(k in s for k in ("photo", "hyperreal", "clay", "scan")):
        return "studio"
    if any(k in d for k in ("ui_", "_ui", "dashboard", "app_screen")):
        return "ui"
    if "diagram" in d:
        return "lines"
    if "isometric" in d:
        return "iso"
    return "geometric"


def _focal(comp: str) -> tuple:
    table = [
        ("thirds_left", (0.34, 0.5)), ("thirds_right", (0.66, 0.5)),
        ("negative_space_right", (0.3, 0.52)), ("negative_space_left", (0.7, 0.52)),
        ("negative_space_top", (0.5, 0.64)), ("golden", (0.38, 0.55)),
        ("asymmetrical", (0.6, 0.45)), ("z_pattern", (0.35, 0.4)),
    ]
    for k, v in table:
        if k in comp:
            return v
    return (0.5, 0.5)


def _mood_energy(mood: str) -> float:
    for k, v in (("energetic", 0.95), ("bold", 0.9), ("playful", 0.9), ("cinematic", 0.8),
                 ("futuristic", 0.75), ("minimal", 0.2), ("calm", 0.3), ("serene", 0.2),
                 ("precise", 0.4), ("academic", 0.4), ("premium", 0.35), ("clean", 0.3)):
        if k in mood:
            return v
    return 0.5


def _grain_for(texture: str) -> float:
    for k, v in (("untextured", 0.0), ("matte", 0.03), ("paper", 0.09), ("linen", 0.08), ("charcoal", 0.12),
                 ("concrete", 0.12), ("parchment", 0.09), ("leather", 0.1), ("terrazzo", 0.1),
                 ("glossy", 0.01), ("chrome", 0.01), ("holographic", 0.02)):
        if k in texture:
            return v
    return 0.05


# ---- low level helpers -------------------------------------------------------
def _lin_gradient(size, c1, c2, vertical_weight=1.0):
    w, h = size
    v = Image.linear_gradient("L").resize((w, h), Image.BILINEAR)
    hz = Image.linear_gradient("L").rotate(90, expand=True).resize((w, h), Image.BILINEAR)
    mask = Image.blend(v, hz, 1.0 - vertical_weight)
    return Image.composite(Image.new("RGB", size, c2), Image.new("RGB", size, c1), mask)


def _radial(size, center, c_in, c_out, spread=1.0):
    w, h = size
    rg = Image.radial_gradient("L").resize((int(2 * w * spread), int(2 * h * spread)), Image.BILINEAR)
    cx, cy = int(center[0] * w), int(center[1] * h)
    ox, oy = int(w * spread) - cx, int(h * spread) - cy
    mask = rg.crop((ox, oy, ox + w, oy + h))
    return Image.composite(Image.new("RGB", size, c_out), Image.new("RGB", size, c_in), mask)


def _shadow(base: Image.Image, draw_fn, blur, offset=(0, 0), opacity=110):
    layer = Image.new("L", base.size, 0)
    draw_fn(ImageDraw.Draw(layer), 255)
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    layer = ImageChops.offset(layer, offset[0], offset[1]).point(lambda p: p * opacity // 255)
    black = Image.new("RGBA", base.size, (0, 0, 0, 0))
    black.putalpha(layer)
    base.alpha_composite(black)


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _lum(c):
    return (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255


# ---- families ------------------------------------------------------------------
def _geometric(img, pal, rng, fx, fy, energy, s):
    w, h = img.size
    n = int(7 + energy * 14)
    cx, cy = fx * w, fy * h
    for i in range(n):
        col = pal[1 + rng.randrange(4)]
        a = rng.randint(150, 235)
        r = int(min(w, h) * rng.uniform(0.07, 0.3) * (1.0 - i / (n * 1.6)))
        x = cx + rng.gauss(0, w * 0.2)
        y = cy + rng.gauss(0, h * 0.2)
        kind = rng.choice(("circle", "ring", "rect", "tri", "half"))
        box = (x - r, y - r, x + r, y + r)

        def draw(d, fill, kind=kind, box=box, r=r, x=x, y=y):
            if kind == "circle":
                d.ellipse(box, fill=fill)
            elif kind == "ring":
                d.ellipse(box, outline=fill, width=max(2, r // 4))
            elif kind == "rect":
                d.rounded_rectangle(box, radius=r // 5, fill=fill)
            elif kind == "tri":
                d.polygon([(x, y - r), (x + r, y + r), (x - r, y + r)], fill=fill)
            else:
                d.pieslice(box, 180, 360, fill=fill)

        _shadow(img, draw, blur=r * 0.25 + 2, offset=(int(r * 0.12), int(r * 0.2)), opacity=90)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw(ImageDraw.Draw(layer), col + (a,))
        img.alpha_composite(layer)


def _organic(img, pal, rng, fx, fy, energy, s):
    w, h = img.size
    n = int(14 + energy * 22)
    for i in range(n):
        col = pal[rng.randrange(1, 5)]
        r = int(min(w, h) * rng.uniform(0.08, 0.34))
        x = fx * w + rng.gauss(0, w * 0.22)
        y = fy * h + rng.gauss(0, h * 0.22)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        pts = []
        k = 9
        for j in range(k):
            ang = 2 * math.pi * j / k
            rr = r * rng.uniform(0.6, 1.1)
            pts.append((x + math.cos(ang) * rr, y + math.sin(ang) * rr * rng.uniform(0.6, 1.0)))
        d.polygon(pts, fill=_mix(col, pal[4], 0.15) + (rng.randint(150, 215),))
        layer = layer.filter(ImageFilter.GaussianBlur(r * rng.uniform(0.02, 0.1)))
        img.alpha_composite(layer)
    # dry-brush strokes
    stroke = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(stroke)
    for _ in range(int(40 + energy * 60)):
        x, y = fx * w + rng.gauss(0, w * 0.3), fy * h + rng.gauss(0, h * 0.3)
        L = rng.uniform(0.05, 0.2) * w
        a = rng.uniform(-0.6, 0.6)
        d.line([(x, y), (x + math.cos(a) * L, y + math.sin(a) * L)],
               fill=pal[rng.randrange(2, 5)] + (rng.randint(90, 170),), width=max(2, int(h * 0.008)))
    img.alpha_composite(stroke.filter(ImageFilter.GaussianBlur(1.2)))


def _ui(img, pal, rng, fx, fy, energy, s):
    w, h = img.size
    m = int(min(w, h) * 0.07)
    dark = _lum(pal[0]) < 0.5
    card = (255, 255, 255) if not dark else (255, 255, 255)
    # decorative blobs behind the glass
    blobs = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(blobs)
    for i in range(4):
        r = int(min(w, h) * rng.uniform(0.15, 0.3))
        x, y = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        bd.ellipse((x - r, y - r, x + r, y + r), fill=pal[1 + i % 4] + (200,))
    img.alpha_composite(blobs.filter(ImageFilter.GaussianBlur(min(w, h) * 0.08)))

    def glass(box, rad, alpha=46):
        _shadow(img, lambda d, f: d.rounded_rectangle(box, radius=rad, fill=f),
                blur=rad * 0.8, offset=(0, int(rad * 0.5)), opacity=80)
        crop = img.crop(box).filter(ImageFilter.GaussianBlur(rad * 0.35))
        mask = Image.new("L", crop.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0) + crop.size, radius=rad, fill=255)
        img.paste(crop, box[:2], mask)
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle(box, radius=rad, fill=card + (alpha,), outline=card + (110,), width=max(2, rad // 10))
        img.alpha_composite(layer)

    rad = int(m * 0.55)
    side_w = int(w * 0.18)
    glass((m, m, m + side_w, h - m), rad)
    glass((m * 2 + side_w, m, w - m, int(h * 0.2)), rad)
    # KPI cards
    gx0, gx1 = m * 2 + side_w, w - m
    kw = (gx1 - gx0 - 2 * m) // 3
    ky0, ky1 = int(h * 0.2) + m, int(h * 0.2) + m + int(h * 0.2)
    for i in range(3):
        x0 = gx0 + i * (kw + m)
        glass((x0, ky0, x0 + kw, ky1), rad)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((x0 + m // 2, ky0 + m // 2, x0 + m // 2 + kw * 0.45, ky0 + m // 2 + m * 0.35),
                            radius=m // 8, fill=pal[4] + (190,))
        d.rounded_rectangle((x0 + m // 2, ky0 + m * 1.2, x0 + m // 2 + kw * 0.7, ky0 + m * 1.2 + m * 0.8),
                            radius=m // 6, fill=pal[3] + (255,))
    # chart card
    cy0 = ky1 + m
    glass((gx0, cy0, gx1, h - m), rad)
    d = ImageDraw.Draw(img)
    bars = 12
    bw = (gx1 - gx0 - m * 2) / (bars * 1.6)
    base = h - m * 1.6
    maxh = (h - m * 1.6) - (cy0 + m * 1.2)
    val = rng.uniform(0.3, 0.6)
    pts = []
    for i in range(bars):
        val = min(1.0, max(0.18, val + rng.uniform(-0.2, 0.25)))
        x0 = gx0 + m + i * bw * 1.6
        d.rounded_rectangle((x0, base - maxh * val, x0 + bw, base), radius=int(bw * 0.3),
                            fill=_mix(pal[2], pal[3], i / bars) + (235,))
        pts.append((x0 + bw / 2, base - maxh * min(1.0, val + 0.15)))
    d.line(pts, fill=pal[4] + (255,), width=max(3, int(h * 0.006)), joint="curve")
    for p in pts:
        d.ellipse((p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5), fill=pal[4])
    # sidebar items
    for i in range(6):
        y = m * 2 + i * m * 1.3
        d.rounded_rectangle((m * 1.5, y, m * 1.5 + side_w * (0.8 if i else 0.55), y + m * 0.45), radius=m // 4,
                            fill=(pal[3] if i == 0 else (255, 255, 255)) + (230 if i == 0 else 110,))


def _lines(img, pal, rng, fx, fy, energy, s):
    w, h = img.size
    d = ImageDraw.Draw(img)
    ink = pal[4]
    faint = ink + (45,)
    step = int(min(w, h) / 24)
    for x in range(0, w, step):
        d.line([(x, 0), (x, h)], fill=faint, width=1 if x % (step * 4) else 2)
    for y in range(0, h, step):
        d.line([(0, y), (w, y)], fill=faint, width=1 if y % (step * 4) else 2)
    cx, cy = fx * w, fy * h
    n = int(8 + energy * 14)
    for i in range(n):
        r = min(w, h) * (0.05 + 0.5 * i / n)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=ink + (int(220 - 150 * i / n),), width=max(2, int(h * 0.003)))
    for _ in range(int(5 + energy * 8)):
        a = rng.uniform(0, 2 * math.pi)
        r = min(w, h) * rng.uniform(0.2, 0.55)
        d.line([(cx, cy), (cx + math.cos(a) * r, cy + math.sin(a) * r)], fill=pal[3] + (230,), width=max(2, int(h * 0.004)))
        px, py = cx + math.cos(a) * r, cy + math.sin(a) * r
        rr = max(5, int(h * 0.012))
        d.ellipse((px - rr, py - rr, px + rr, py + rr), outline=pal[3] + (255,), width=3)
    side = min(w, h) * 0.33
    d.rectangle((cx - side, cy - side, cx + side, cy + side), outline=ink + (255,), width=max(3, int(h * 0.005)))
    d.polygon([(cx, cy - side), (cx + side, cy + side), (cx - side, cy + side)], outline=pal[3] + (255,), width=max(3, int(h * 0.005)))


def _iso(img, pal, rng, fx, fy, energy, s):
    w, h = img.size
    tile = min(w, h) * 0.075
    cols = [(pal[1], pal[2], pal[3]), (pal[2], pal[3], pal[4]), (pal[0], pal[1], pal[2]), (pal[3], pal[4], pal[2])]
    cx, cy = fx * w, fy * h + tile * 2
    cells = []
    for gx in range(-4, 5):
        for gy in range(-4, 5):
            dist = math.hypot(gx, gy)
            if dist > 4.2 or rng.random() > 0.78 - 0.25 * (1 - energy):
                continue
            cells.append((gx + gy, gx, gy, int(rng.randint(1, 3) * (1.6 - dist / 5))))
    cells.sort()
    for _, gx, gy, z in cells:
        top, left, right = cols[rng.randrange(len(cols))]
        ox = cx + (gx - gy) * tile
        oy = cy + (gx + gy) * tile * 0.5
        hgt = max(1, z) * tile * 0.9
        t = [(ox, oy - hgt), (ox + tile, oy - hgt + tile * 0.5), (ox, oy - hgt + tile), (ox - tile, oy - hgt + tile * 0.5)]
        lft = [t[3], t[2], (ox, oy + tile), (ox - tile, oy + tile * 0.5)]
        rgt = [t[2], t[1], (ox + tile, oy + tile * 0.5), (ox, oy + tile)]
        _shadow(img, lambda d, f, p=lft + rgt: d.polygon(p, fill=f), blur=tile * 0.3, offset=(int(tile * 0.4), int(tile * 0.3)), opacity=70)
        d = ImageDraw.Draw(img)
        d.polygon(lft, fill=_mix(left, (0, 0, 0), 0.25))
        d.polygon(rgt, fill=_mix(right, (0, 0, 0), 0.1))
        d.polygon(t, fill=top)


def _pixel(img, pal, rng, fx, fy, energy, s):
    w, h = img.size
    px = max(4, int(min(w, h) / 64))
    gw, gh = w // px, h // px
    small = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
    d = ImageDraw.Draw(small)
    horizon = int(gh * (0.55 + 0.1 * (fy - 0.5)))
    for i in range(horizon):
        d.line([(0, i), (gw, i)], fill=_mix(pal[1], pal[3], i / max(1, horizon)) + (255,))
    for _ in range(int(6 + energy * 10)):
        x, y, r = rng.randrange(gw), rng.randrange(max(1, horizon)), rng.randint(2, 6)
        d.ellipse((x - r, y - r, x + r, y + r), fill=pal[4] + (255,))
    x = 0
    while x < gw:
        bw = rng.randint(3, 8)
        bh = rng.randint(int(gh * 0.1), int(gh * 0.45))
        d.rectangle((x, horizon - bh, x + bw, gh), fill=_mix(pal[0], pal[2], rng.random() * 0.5) + (255,))
        for wy in range(horizon - bh + 2, horizon, 3):
            for wx in range(x + 1, x + bw, 2):
                if rng.random() < 0.4:
                    d.point((wx, wy), fill=pal[3] + (255,))
        x += bw + rng.randint(0, 2)
    d.rectangle((0, horizon, gw, gh), fill=pal[0] + (255,))
    big = small.resize((w, h), Image.NEAREST)
    img.alpha_composite(big)


def _studio(img, pal, rng, fx, fy, energy, s, lighting):
    w, h = img.size
    m = min(w, h)
    floor_y = h * 0.68
    d = ImageDraw.Draw(img)
    d.rectangle((0, floor_y, w, h), fill=_mix(pal[0], pal[1], 0.25) + (110,))
    warm = (255, 214, 160) if any(k in lighting for k in ("golden", "candle")) else (255, 255, 255)
    lx = -0.5 if fx >= 0.5 else 0.5   # light comes from the side opposite the focal weight

    def sphere(cx, cy, r, base):
        _shadow(img, lambda dd, f: dd.ellipse((cx - r * 0.95, cy + r * 0.86, cx + r * 0.95, cy + r * 1.1), fill=f),
                blur=r * 0.12, offset=(int(-lx * r * 0.35), 0), opacity=170)
        size = int(r * 2)
        shade = _radial((size, size), (0.5 - lx * 0.3, 0.38), _mix(base, warm, 0.55), _mix(base, (0, 0, 0), 0.7), spread=0.62)
        mask = Image.new("L", (size, size), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
        tile = shade.convert("RGBA")
        tile.putalpha(mask)
        img.alpha_composite(tile, (int(cx - r), int(cy - r)))
        # specular
        sp = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sp)
        sx, sy = size * (0.5 - lx * 0.45), size * 0.28
        sd.ellipse((sx - r * 0.22, sy - r * 0.14, sx + r * 0.22, sy + r * 0.14), fill=(255, 255, 255, 190))
        sp = sp.filter(ImageFilter.GaussianBlur(r * 0.06))
        sp.putalpha(ImageChops.multiply(sp.getchannel("A"), mask))
        img.alpha_composite(sp, (int(cx - r), int(cy - r)))

    r1 = m * 0.2
    cx = fx * w
    for (dx, r, depth, col) in ((0.0, r1, 0.16, pal[3]), (-1.55, m * 0.075, 0.05, pal[2]), (1.4, m * 0.05, 0.1, pal[1])):
        x = cx + dx * r1
        sphere(x, floor_y + m * depth - r, r, col)


# ---- effects ---------------------------------------------------------------------
def _lighting_fx(img, pal, lighting, fx, fy, rng):
    w, h = img.size
    if "god_rays" in lighting or "volumetric" in lighting:
        rays = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(rays)
        ox, oy = w * (0.15 if fx > 0.5 else 0.85), -h * 0.1
        for i in range(9):
            a = math.radians(rng.uniform(55, 125))
            spread = math.radians(rng.uniform(2, 5))
            L = h * 1.8
            d.polygon([(ox, oy), (ox + math.cos(a - spread) * L, oy + math.sin(a - spread) * L),
                       (ox + math.cos(a + spread) * L, oy + math.sin(a + spread) * L)], fill=(255, 245, 220, 34))
        img.alpha_composite(rays.filter(ImageFilter.GaussianBlur(h * 0.012)))
    if any(k in lighting for k in ("neon", "bioluminescent")):
        glow = img.filter(ImageFilter.GaussianBlur(h * 0.02))
        img.alpha_composite(Image.eval(glow, lambda p: p).point(lambda p: p if p > 200 else 0))
        bright = glow.point(lambda p: int(p * 0.55))
        img.paste(ImageChops.add(img.convert("RGB"), bright.convert("RGB")).convert("RGBA"))
    if "blinds" in lighting:
        st = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(st)
        step = int(h / 14)
        for y in range(0, h, step):
            d.polygon([(0, y), (w, y - step * 0.6), (w, y - step * 0.6 + step * 0.45), (0, y + step * 0.45)], fill=(0, 0, 0, 55))
        img.alpha_composite(st.filter(ImageFilter.GaussianBlur(2)))
    if any(k in lighting for k in ("low_key", "chiaroscuro", "rembrandt", "candle")):
        strength = 0.8
    elif any(k in lighting for k in ("high_key", "overcast", "soft_diffused", "softbox", "mist")):
        strength = 0.25
    else:
        strength = 0.5
    # vignette toward the focal point
    vig = _radial(img.size, (fx, fy), (255, 255, 255), (int(255 * (1 - strength)),) * 3, spread=0.75).convert("L")
    base = img.convert("RGB")
    dark = ImageChops.multiply(base, Image.merge("RGB", (vig, vig, vig)))
    img.paste(dark.convert("RGBA"))
    if "golden" in lighting or "candle" in lighting:
        tint = Image.new("RGBA", img.size, (255, 170, 80, 38))
        img.alpha_composite(tint)
    elif "blue_hour" in lighting or "fluorescent" in lighting:
        img.alpha_composite(Image.new("RGBA", img.size, (90, 130, 255, 30)))


def _grain(img, amount, seed):
    """Seeded film grain (effect_noise is unseeded, which would break reproducibility)."""
    if amount <= 0:
        return
    w, h = img.size
    noise = Image.frombytes("L", (w, h), random.Random(seed ^ 0x5EED).randbytes(w * h))
    noise = Image.merge("RGB", (noise, noise, noise))
    soft = Image.blend(Image.new("RGB", (w, h), (128, 128, 128)), noise, min(1.0, amount * 1.2))
    out = ImageChops.add(img.convert("RGB"), soft, scale=1.0, offset=-128)
    img.paste(out.convert("RGBA"))


def render(values: dict, size: tuple, seed: int = 0, supersample: int = SUPERSAMPLE) -> Image.Image:
    """Render one image from a parameter selection."""
    w, h = size
    ss = supersample
    while ss > 1 and (w * ss) * (h * ss) > MAX_PIXELS:
        ss -= 1
    W, H = w * ss, h * ss
    rng = random.Random(seed)
    pal = palette_from_values(values)
    fx, fy = _focal(values["composition_and_framing"])
    energy = min(1.0, _mood_energy(values["mood_and_tone"]) * _first_word(values.get("detail_level", ""), DETAIL, 1.0))
    lighting = values["lighting_and_atmosphere"]
    family = style_family(values["visual_style_and_medium"], values["domain_and_use_case"])

    dark_bg = any(k in lighting for k in ("low_key", "neon", "chiaroscuro", "blue_hour", "bioluminescent")) or \
        "black" in values["environment_and_background"] or "data_center" in values["environment_and_background"]
    light_bg = any(k in lighting for k in ("high_key", "overcast", "soft_diffused")) or "white" in values["environment_and_background"]
    if dark_bg and not light_bg:
        c1, c2 = _mix(pal[0], (0, 0, 0), 0.35), _mix(pal[0], pal[1], 0.5)
    elif light_bg and not dark_bg:
        c1, c2 = _mix(pal[4], (255, 255, 255), 0.4), _mix(pal[4], pal[3], 0.25)
    else:
        c1, c2 = _mix(pal[0], pal[1], 0.2), _mix(pal[1], pal[2], 0.35)
    if family in ("lines",):
        c1, c2 = _mix(pal[0], (0, 0, 0), 0.2), _mix(pal[0], pal[1], 0.55)
    bg = _radial((W, H), (fx, fy), c2, c1, spread=0.9) if rng.random() < 0.7 else _lin_gradient((W, H), c1, c2, 0.8)
    img = bg.convert("RGBA")

    if family == "geometric":
        _geometric(img, pal, rng, fx, fy, energy, ss)
    elif family == "organic":
        _organic(img, pal, rng, fx, fy, energy, ss)
    elif family == "ui":
        _ui(img, pal, rng, fx, fy, energy, ss)
    elif family == "lines":
        _lines(img, pal, rng, fx, fy, energy, ss)
    elif family == "iso":
        _iso(img, pal, rng, fx, fy, energy, ss)
    elif family == "pixel":
        _pixel(img, pal, rng, fx, fy, energy, ss)
    else:
        _studio(img, pal, rng, fx, fy, energy, ss, lighting)

    _lighting_fx(img, pal, lighting, fx, fy, rng)
    if family in ("geometric", "organic", "lines", "iso"):
        _symmetrize(img, values.get("symmetry", ""))
    grain = _grain_for(values["texture_and_material"])
    add = GRAIN_ADD.get(values.get("grain_level", "").split("_")[0], 0.0)
    grain = 0.0 if add is None else grain + add
    _grain(img, grain, seed)
    out = img.convert("RGB").resize((w, h), Image.LANCZOS)
    c = _first_word(values.get("contrast_level", ""), CONTRAST, 1.0)
    if c != 1.0:
        out = ImageEnhance.Contrast(out).enhance(c)
    if family == "organic" or "sketch" in values["visual_style_and_medium"]:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))
    else:
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=40, threshold=2))
    return out
