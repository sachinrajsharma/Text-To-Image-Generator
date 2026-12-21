"""Fast 3D-shaded object renderer: a recognisable subject in about a second on CPU.

Each object is a small implicit shape (a height field built from a smooth
formula) lit with diffuse + specular + rim light, then placed on a studio floor
with a contact shadow and a soft reflection. Palette, lighting, composition,
contrast and grain come from the normal parameter selection, so the
self-learning loop works exactly as for the abstract renderer.

Needs numpy (a few MB). Add objects by writing one shape function and one row
in OBJECTS.
"""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

from .procedural import CONTRAST, GRAIN_ADD, _first_word, _grain, _grain_for, _mix, palette_from_values


def _sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# ---- shapes: (X, Y) in object units (about -1..1) -> q, inside where q > 0 ---------
def _apple(X, Y):
    dim = np.exp(-(X / 0.32) ** 2)
    Yw = Y + 0.34 * dim * _sm(-0.1, 0.7, Y) - 0.09 * dim * _sm(0.1, -0.7, Y)
    A = 1.08 - 0.14 * Yw
    return 1 - (X / A) ** 2 - (Yw / 0.95) ** 2


def _pear(X, Y):
    dim = np.exp(-(X / 0.2) ** 2)
    Yw = Y + 0.16 * dim * _sm(0.3, 0.95, Y)
    A = 0.42 + 0.62 * _sm(0.7, -0.8, Y)
    return 1 - (X / A) ** 2 - (Yw / 1.2) ** 2


def _orange(X, Y):
    dim = np.exp(-(X / 0.18) ** 2)
    return 1 - X ** 2 - ((Y + 0.1 * dim * _sm(0.4, 0.95, Y)) / 0.96) ** 2


def _lemon(X, Y):
    return 1 - (np.abs(X) / 1.3) ** 2.3 - (np.abs(Y) / 0.82) ** 2


def _tomato(X, Y):
    dim = np.exp(-(X / 0.4) ** 2)
    Yw = Y + 0.22 * dim * _sm(0.1, 0.7, Y)
    return 1 - (X / 1.12) ** 2 - (Yw / 0.86) ** 2


def _egg(X, Y):
    return 1 - (X / (0.78 * (1 - 0.13 * Y))) ** 2 - (Y / 1.05) ** 2


def _ball(X, Y):
    return 1 - X ** 2 - Y ** 2


def _rev(R, Y, X, lo=-1.0, hi=1.0):
    q = R ** 2 - X ** 2
    return np.where((Y > lo) & (Y < hi), q, -1.0)


def _bottle(X, Y):
    R = 0.62 * (1 - _sm(0.0, 0.5, Y) * 0.68)
    R = R * np.sqrt(np.clip(1 - (np.clip(-Y - 0.8, 0, None) / 0.2) ** 2, 0, 1))
    return _rev(R, Y, X, -1.0, 1.0)


def _vase(X, Y):
    R = 0.34 + 0.52 * np.clip(np.sin(np.pi * np.clip((Y + 1) / 1.55, 0, 1)), 0, None) ** 1.25 + 0.12 * _sm(0.78, 1.0, Y)
    R = R * np.sqrt(np.clip(1 - (np.clip(-Y - 0.85, 0, None) / 0.15) ** 2, 0, 1))
    return _rev(R, Y, X, -1.0, 1.0)


def _mug(X, Y):
    R = 0.78 * np.sqrt(np.clip(1 - (np.clip(-Y - 0.82, 0, None) / 0.18) ** 2, 0, 1))
    return _rev(R, Y, X, -1.0, 0.82)


def _tube(X, Y, w, c, half):
    """Round-section tube along a centre line c(X) with half-width w(X)."""
    q = w ** 2 - (Y - c) ** 2
    return np.where(np.abs(X) < half, q, -1.0)


def _banana(X, Y):
    half = 1.38
    t = np.clip(X / half, -1, 1)
    w = 0.27 * np.clip(1 - t ** 4, 0, 1) ** 0.5
    c = 0.42 * t ** 2 - 0.2
    return _tube(X, Y, w, c, half)


_CROI_MAX = 1.32   # half-angle of the crescent (radians)


def _croissant_fields(X, Y):
    """Polar view of the crescent: angle along it, offset from its centre line, segment bulge, tip envelope."""
    Xs, Yc = X * 0.72, Y + 0.5
    phi = np.arctan2(Xs, Yc)
    r = np.hypot(Xs, Yc)
    env = np.clip(np.cos(np.clip(phi / _CROI_MAX, -1, 1) * math.pi / 2), 0, 1) ** 0.75
    crest = np.abs(np.sin(phi * 4.6)) ** 0.45          # 0 in the creases between segments, 1 on a crest
    return phi, r - 1.05, 0.6 + 0.4 * crest, env, crest


def _croissant(X, Y):
    phi, d, bulge, env, _ = _croissant_fields(X, Y)
    w = 0.56 * env ** 0.8 * bulge
    q = w ** 2 - d ** 2
    return np.where((np.abs(phi) < _CROI_MAX) & (w > 0.02), q, -1.0)


# cupcake = a revolved wrapper + three frosting tiers + a cherry, merged with max()
_CUP_TIERS = ((0.0, 0.42, 0.88), (0.38, 0.30, 0.66), (0.66, 0.26, 0.42), (0.97, 0.17, 0.17))   # (yc, h, R0)


def _cup_profile(Y):
    parts = [np.where((Y > -1.0) & (Y < -0.05), 0.55 + 0.25 * (Y + 1) / 0.95, 0.0)]
    for yc, h, r0 in _CUP_TIERS:
        parts.append(r0 * np.sqrt(np.clip(1 - ((Y - yc) / h) ** 2, 0, 1)))
    return parts


def _cupcake(X, Y):
    best = None
    for R in _cup_profile(Y):
        q = np.where(R > 0, R ** 2 - X ** 2, -1.0)
        best = q if best is None else np.maximum(best, q)
    return best


def _bowl(X, Y):
    R = np.where(Y > -0.6, np.sqrt(np.clip(1.3225 - (Y - 0.45) ** 2, 0, None)), 0.45)
    return _rev(R, Y, X, -0.75, 0.45)


def _book(X, Y):
    return 1 - (np.abs(X) / 0.78) ** 10 - (np.abs(Y) / 1.0) ** 10


# name: (shape, vertical extent, base colours, shininess, spec strength, bump)
OBJECTS = {
    "apple": (_apple, 1.0, "apple", 60, 0.9, 0.0),
    "pear": (_pear, 1.2, "pear", 30, 0.45, 0.0),
    "orange": (_orange, 0.96, "orange", 18, 0.35, 0.02),
    "lemon": (_lemon, 0.85, "lemon", 25, 0.4, 0.012),
    "tomato": (_tomato, 0.9, "tomato", 70, 0.9, 0.0),
    "egg": (_egg, 1.05, "egg", 40, 0.4, 0.0),
    "ball": (_ball, 1.0, "ball", 50, 0.7, 0.0),
    "bottle": (_bottle, 1.0, "bottle", 120, 1.0, 0.0),
    "vase": (_vase, 1.0, "vase", 80, 0.8, 0.0),
    "mug": (_mug, 0.9, "mug", 80, 0.8, 0.0),
    "banana": (_banana, 0.5, "banana", 45, 0.55, 0.0),
    "croissant": (_croissant, 0.75, "croissant", 38, 0.5, 0.0),
    "cupcake": (_cupcake, 1.08, "cupcake", 40, 0.5, 0.0),
    "bowl": (_bowl, 0.75, "bowl", 90, 0.8, 0.0),
    "book": (_book, 1.0, "book", 12, 0.18, 0.008),
}
EXACT_FLOOR = {"banana", "croissant", "cupcake", "bowl", "book"}
WIDTH = {"lemon": 1.3, "tomato": 1.1, "apple": 1.05, "mug": 1.2, "banana": 1.4, "croissant": 1.7, "bowl": 1.15}   # horizontal half-extent, for sizing
ALIASES = {"cup": "mug", "coffee": "mug", "football": "ball", "soccer": "ball", "basketball": "ball",
           "sphere": "ball", "globe": "ball", "tomatoes": "tomato", "apples": "apple", "pears": "pear",
           "oranges": "orange", "lemons": "lemon", "eggs": "egg", "bottles": "bottle", "vases": "vase",
           "mugs": "mug", "balls": "ball", "cups": "mug", "bananas": "banana", "croissants": "croissant",
           "cupcakes": "cupcake", "muffin": "cupcake", "muffins": "cupcake", "bowls": "bowl", "books": "book",
           "novel": "book", "textbook": "book", "notebook": "book"}


def detect_object(text: str) -> str | None:
    for w in text.lower().replace(",", " ").split():
        w = ALIASES.get(w, w)
        if w in OBJECTS:
            return w
    return None


def _noise(nrng, H, W, div):
    """Smooth value noise at 1/div resolution, 0..1."""
    small = (nrng.random((max(2, H // div), max(2, W // div))) * 255).astype(np.uint8)
    return np.array(Image.fromarray(small).resize((W, H), Image.BICUBIC), np.float32) / 255


def _jitter(c, rng, amount=14):
    return np.array([min(255, max(0, v + rng.uniform(-amount, amount))) for v in c], np.float32)


def _colours(kind, rng, X, Y, noise, streak):
    """Return an H x W x 3 float base colour for the object."""
    H, W = Y.shape
    ones = np.ones((H, W, 1), np.float32)
    if kind == "apple":
        red, yel = _jitter((158, 14, 22), rng), np.array([205, 150, 45], np.float32)
        t = np.clip(0.55 * np.clip((Y + 0.2) / 1.2, 0, 1) * streak + 0.25 * noise, 0, 1)[..., None]
        return red * ones * (1 - t) + yel * t * 0.55
    if kind == "pear":
        g, y = _jitter((170, 190, 60), rng), np.array([215, 190, 80], np.float32)
        t = np.clip(0.6 * noise + 0.3 * (Y + 1) / 2, 0, 1)[..., None]
        return g * ones * (1 - t) + y * t
    if kind == "orange":
        return _jitter((238, 128, 20), rng) * ones * (0.9 + 0.2 * noise[..., None])
    if kind == "lemon":
        return _jitter((246, 214, 40), rng) * ones * (0.92 + 0.14 * noise[..., None])
    if kind == "tomato":
        return _jitter((205, 32, 24), rng) * ones * (0.9 + 0.18 * noise[..., None] * 0.6)
    if kind == "egg":
        return _jitter((236, 214, 184), rng) * ones * (0.97 + 0.04 * noise[..., None])
    if kind == "bottle":
        c = _jitter((30, 110, 70), rng) * ones
        cap = (Y > 0.88)[..., None]
        return np.where(cap, np.array([35, 35, 40], np.float32), c)
    if kind == "vase":
        a, b = _jitter((40, 90, 160), rng), np.array([235, 235, 240], np.float32)
        band = (np.sin(Y * 9) > 0.8)[..., None]
        return np.where(band, b, a * ones)
    if kind == "mug":
        return _jitter((225, 225, 230), rng) * ones
    if kind == "banana":
        b = _jitter((240, 205, 50), rng) * ones * (0.95 + 0.1 * noise[..., None])
        spots = _sm(0.72, 0.86, noise)[..., None] * 0.4
        b = b * (1 - spots) + np.array([110, 75, 30], np.float32) * spots
        tip = _sm(1.2, 1.36, -X)[..., None]
        stem = _sm(1.15, 1.32, X)[..., None]
        b = b * (1 - tip) + np.array([60, 45, 25], np.float32) * tip
        return b * (1 - stem) + np.array([120, 130, 55], np.float32) * stem
    if kind == "croissant":
        phi, d, bulge, env, crest = _croissant_fields(X, Y)
        pale, gold, brown = np.array([238, 196, 120], np.float32), _jitter((222, 148, 58), rng), np.array([140, 74, 26], np.float32)
        t = np.clip(crest ** 0.9, 0, 1)[..., None]
        c = pale * (1 - t) + gold * t
        flake = (0.5 + 0.5 * np.sin(phi * 46 + d * 14 + noise * 0.8))[..., None]      # fine laminated layers
        c = c * (0.9 + 0.16 * flake)
        top = np.clip((Y + 0.15) / 0.85, 0, 1)
        toast = np.clip(0.2 * noise + 0.55 * np.clip(1 - env, 0, 1) ** 1.3 + 0.55 * top * crest ** 1.5 + 0.1, 0, 1)[..., None]
        under = (np.clip(-Y / 0.5, 0, 1) * 0.6)[..., None]                  # paler, softer dough toward the underside
        c = c * (1 - toast * 0.6) + brown * toast * 0.6
        c = c * (1 - under) + pale * under
        return c * ones
    if kind == "cupcake":
        wrap = _jitter(tuple(rng.choice([(212, 84, 118), (80, 150, 200), (235, 190, 60), (130, 190, 120)])), rng)
        pleat = (0.78 + 0.22 * (np.sin(X * 28) * 0.5 + 0.5))[..., None]
        frost = _jitter(tuple(rng.choice([(250, 214, 224), (252, 238, 214), (214, 190, 160)])), rng)
        swirl = (0.93 + 0.07 * np.sin(Y * 24 + X * 3))[..., None]
        cherry = ((X ** 2 + (Y - 0.97) ** 2) < 0.185 ** 2)[..., None]
        base = np.where((Y < -0.05)[..., None], wrap * ones * pleat, frost * ones * swirl)
        return np.where(cherry, np.array([185, 20, 40], np.float32), base)
    if kind == "bowl":
        c = _jitter((70, 120, 175), rng) * ones
        band = (np.abs(Y - 0.2) < 0.06)[..., None]
        return np.where(band, np.array([240, 240, 245], np.float32), c)
    if kind == "book":
        cov = _jitter(tuple(rng.choice([(150, 36, 40), (30, 70, 120), (40, 100, 70), (60, 50, 90)])), rng) * ones
        spine = (X < -0.66)[..., None]
        groove = (np.abs(X + 0.66) < 0.02)[..., None]
        cov = np.where(spine, cov * 0.78, cov)
        return np.where(groove, cov * 0.5, cov) * (0.94 + 0.08 * (Y + 1) / 2)[..., None]
    return _jitter((200, 60, 60), rng) * ones   # ball: stripes added below


def render_object(kind: str, values: dict, size: tuple, seed: int = 0) -> Image.Image:
    shape, yext, colkind, shin, sstr, bump = OBJECTS[kind]
    W, H = size
    ss = 2 if W * H <= 600_000 else 1
    W2, H2 = W * ss, H * ss
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    pal = palette_from_values(values)
    lighting = values["lighting_and_atmosphere"]
    comp = values["composition_and_framing"]

    # layout
    fx = 0.34 if "thirds_left" in comp or "negative_space_right" in comp else \
        0.66 if "thirds_right" in comp or "negative_space_left" in comp else 0.5
    scale = 0.36 if "macro" in comp or "close_up" in comp else 0.22 if "wide" in comp or "panoramic" in comp else 0.3
    S = min(W2, H2) * scale / max(yext, 0.8, WIDTH.get(kind, 0.0))
    S = min(S, H2 * 0.34)
    cx, cy = fx * W2, H2 * 0.5 + (S * (yext - 1.0) * 0.5)
    floor_line = cy + S * yext * 0.93

    ys, xs = np.mgrid[0:H2, 0:W2].astype(np.float32)
    X, Y = (xs - cx) / S, -(ys - cy) / S
    q = shape(X, Y).astype(np.float32)
    inside = q > 0
    if kind in EXACT_FLOOR and inside.any():   # sit the object on the floor wherever its lowest point is
        floor_line = float(np.where(inside.any(1))[0].max()) - 0.03 * S
    Z = np.where(inside, np.sqrt(np.clip(q, 0, None)), 0.0)
    if bump:
        bn = np.array(Image.fromarray((nrng.random((H2 // 4, W2 // 4)) * 255).astype(np.uint8)).resize((W2, H2), Image.BICUBIC), np.float32) / 255
        Z = Z + bump * (bn - 0.5) * inside
    if kind == "croissant":   # laminated layers, flaky chips and blistered crust, as relief
        phi, d, _b, _e, _c = _croissant_fields(X, Y)
        n3, n10 = _noise(nrng, H2, W2, 3), _noise(nrng, H2, W2, 10)
        ridge = np.abs(np.sin(phi * 54 + d * 17 + n10 * 0.5))
        Z = Z + inside * (0.009 * ridge + 0.008 * (n3 - 0.5) + 0.016 * (n10 - 0.5))
    for _ in range(1 if kind == "croissant" else 2):   # light smoothing so the normals have no pixel stair-steps
        for ax in (0, 1):
            Z = (np.roll(Z, 1, ax) + Z + np.roll(Z, -1, ax)) / 3.0
    gy, gx = np.gradient(Z)
    nx, ny, nz = -gx * S, gy * S * -1, np.ones_like(Z)
    n = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
    nx, ny, nz = nx / n, ny / n, nz / n

    # light from the parameters
    lx = 0.55 if fx < 0.5 else -0.55
    if "rim" in lighting or "backlit" in lighting:
        L = np.array([-lx * 0.6, 0.5, -0.2])
    elif "golden" in lighting:
        L = np.array([-lx * 1.1, 0.35, 0.6])
    elif "low_key" in lighting or "chiaroscuro" in lighting or "rembrandt" in lighting:
        L = np.array([-lx * 1.3, 0.7, 0.4])
    else:
        L = np.array([-lx, 0.65, 0.7])
    L = L / np.linalg.norm(L)
    amb = 0.12 if any(k in lighting for k in ("low_key", "chiaroscuro")) else (0.42 if kind == "croissant" else 0.32)
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    Hv = L + np.array([0, 0, 1.0])
    Hv = Hv / np.linalg.norm(Hv)
    spec = np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1) ** shin
    rim = np.clip(1 - nz, 0, 1) ** 2.5
    rim_k = 0.9 if ("rim" in lighting or "backlit" in lighting) else 0.3

    noise = np.array(Image.fromarray((nrng.random((H2 // 6, W2 // 6)) * 255).astype(np.uint8)).resize((W2, H2), Image.BICUBIC), np.float32) / 255
    streak = np.array(Image.fromarray((nrng.random((8, max(2, W2 // 4))) * 255).astype(np.uint8)).resize((W2, H2), Image.BICUBIC), np.float32) / 255
    base = _colours(colkind, rng, X, Y, noise, streak)
    if kind == "ball":
        ang = np.arctan2(X, Z + 1e-3)
        base = np.where((np.sin(ang * 5) > 0.2)[..., None], np.array([245, 245, 245], np.float32), base)
    shade = amb + (1 - amb) * diff
    col = base * shade[..., None] + spec[..., None] * 255 * sstr * np.array([1.0, 0.97, 0.93]) \
        + rim[..., None] * rim_k * np.array([150, 150, 160]) * 0.35
    if "golden" in lighting or "candle" in lighting:
        col = col * np.array([1.06, 0.97, 0.84])
    if kind == "croissant":
        _, _, _, env, crest = _croissant_fields(X, Y)
        col = col * (0.62 + 0.38 * crest ** 0.7)[..., None]                       # shade in the creases between segments
        edge = np.clip(1 - nz, 0, 1) ** 1.5 * np.clip(diff + 0.35, 0, 1)
        col = col + (edge * 0.55)[..., None] * np.array([255, 150, 60]) * inside[..., None]   # light through thin edges
    col = np.clip(col, 0, 255)

    # background: studio sweep from the palette
    dark = any(k in lighting for k in ("low_key", "neon", "chiaroscuro", "blue_hour")) or "black" in values["environment_and_background"]
    top = _mix(pal[0], pal[1], 0.4) if dark else _mix(pal[4], pal[2], 0.22)
    bot = _mix(pal[0], (0, 0, 0), 0.4) if dark else _mix(pal[4], pal[2], 0.45)
    t = np.linspace(0, 1, H2, dtype=np.float32)[:, None, None]
    bg = np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t
    vx = np.linspace(-1, 1, W2, dtype=np.float32)[None, :, None]
    bg = np.broadcast_to(bg, (H2, W2, 3)) * (1 - 0.18 * vx ** 2)
    floor = (ys > floor_line - S * 0.12)[..., None]
    bg = np.where(floor, bg * (0.8 if not dark else 0.7), bg)
    im = Image.fromarray(bg.astype(np.uint8)).convert("RGBA")

    # contact shadow
    sh = Image.new("L", im.size, 0)
    if kind in EXACT_FLOOR and inside.any():   # shadow shaped like the object itself
        rows = np.where(inside.any(1))[0]
        r0, r1 = int(rows.min()), int(rows.max())
        foot = Image.fromarray((inside[r0:r1 + 1] * 255).astype(np.uint8))
        foot = foot.resize((W2, max(2, int((r1 - r0) * 0.22))), Image.BILINEAR)
        sh.paste(foot.point(lambda v: int(v * 0.62)), (0, int(floor_line - foot.size[1] * 0.45)))
        sh = sh.filter(ImageFilter.GaussianBlur(S * 0.05))
    else:
        ImageDraw.Draw(sh).ellipse((cx - S * 0.95, floor_line - S * 0.07, cx + S * 1.1, floor_line + S * 0.2), fill=170)
        sh = sh.filter(ImageFilter.GaussianBlur(S * 0.09))
    black = Image.new("RGBA", im.size, (20, 14, 14, 0))
    black.putalpha(sh)
    im.alpha_composite(black)
    if kind == "croissant":   # a few crumbs on the table
        cd = ImageDraw.Draw(im)
        for _ in range(46):
            x = cx + rng.gauss(0, 0.75) * S
            y = floor_line + rng.uniform(-0.04, 0.2) * S
            r = rng.uniform(0.008, 0.03) * S
            tone = rng.choice([(150, 90, 40), (196, 130, 60), (225, 175, 100), (120, 70, 30)])
            cd.ellipse((x - r + 1, y - r * 0.6 + 2, x + r + 1, y + r * 0.6 + 2), fill=(30, 20, 16, 255))
            cd.ellipse((x - r, y - r * 0.6, x + r, y + r * 0.6), fill=tone + (255,))

    mask = Image.fromarray((inside * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.9 * ss))
    obj = Image.fromarray(col.astype(np.uint8)).convert("RGBA")
    obj.putalpha(mask)
    _accessories(obj, kind, cx, cy, S, rng, yext)

    # soft reflection on the floor
    flip = obj.transpose(Image.FLIP_TOP_BOTTOM)
    shift = int(2 * floor_line - H2)
    flip = ImageChops.offset(flip, 0, shift)
    fade = np.clip(1 - (ys - floor_line) / (S * 0.9), 0, 1) * (ys > floor_line)
    ra = (np.array(flip.getchannel("A"), np.float32) * fade * 0.16).astype(np.uint8)
    flip.putalpha(Image.fromarray(ra))
    im.alpha_composite(flip.filter(ImageFilter.GaussianBlur(3 * ss)))
    im.alpha_composite(obj)

    out = im.convert("RGB")
    grain = _grain_for(values["texture_and_material"])
    add = GRAIN_ADD.get(values.get("grain_level", "").split("_")[0], 0.0)
    g = 0.0 if add is None else min(grain, 0.04) + add * 0.6
    tmp = out.convert("RGBA")
    _grain(tmp, g, seed)
    out = tmp.convert("RGB").resize((W, H), Image.LANCZOS)
    c = _first_word(values.get("contrast_level", ""), CONTRAST, 1.0)
    if c != 1.0:
        out = ImageEnhance.Contrast(out).enhance(c)
    return out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=2))


def _cup_R(y):
    return float(max(np.max(p) for p in _cup_profile(np.array([y], np.float32)) if np.max(p) > 0))


def _accessories(obj, kind, cx, cy, S, rng, yext):
    d = ImageDraw.Draw(obj)
    top = cy - S * (0.55 if kind == "apple" else 0.62 if kind == "tomato" else 0.82 if kind == "pear" else 0.9)
    if kind in ("apple", "pear"):
        sx = cx + S * 0.02
        pts = [(sx - 0.01 * S, top + 0.1 * S), (sx, top - 0.05 * S), (sx + 0.05 * S, top - 0.25 * S), (sx + 0.1 * S, top - 0.35 * S)]
        for w, c in ((0.035 * S, (70, 45, 25, 255)), (0.022 * S, (115, 80, 42, 255))):
            d.line(pts, fill=c, width=max(2, int(w)), joint="curve")
        lx, ly = pts[-1][0] - 0.02 * S, pts[-1][1] + 0.02 * S
        leaf = [(lx, ly), (lx + 0.2 * S, ly - 0.15 * S), (lx + 0.42 * S, ly - 0.1 * S), (lx + 0.33 * S, ly + 0.06 * S), (lx + 0.13 * S, ly + 0.07 * S)]
        d.polygon(leaf, fill=(64, 128, 48, 255))
        d.line([(lx, ly), (lx + 0.38 * S, ly - 0.04 * S)], fill=(150, 200, 100, 255), width=max(2, int(0.01 * S)))
    elif kind == "tomato":
        c = (cx, top + 0.05 * S)
        pts = []
        for i in range(10):
            a = math.pi * 2 * i / 10 - math.pi / 2
            r = 0.36 * S if i % 2 == 0 else 0.13 * S
            pts.append((c[0] + math.cos(a) * r, c[1] + math.sin(a) * r * 0.45))
        d.polygon(pts, fill=(52, 120, 44, 255))
        d.ellipse((c[0] - 0.03 * S, c[1] - 0.05 * S, c[0] + 0.03 * S, c[1] + 0.02 * S), fill=(90, 60, 30, 255))
    elif kind in ("orange", "lemon"):
        r = 0.045 * S
        y = cy - S * (0.94 if kind == "orange" else 0.0)
        x = cx if kind == "orange" else cx - S * 1.28
        d.ellipse((x - r, y - r * 0.6, x + r, y + r * 0.6), fill=(70, 100, 40, 255) if kind == "orange" else (150, 140, 50, 255))
    elif kind == "mug":
        # opening with coffee, and a handle
        rx = S * 0.78
        d.ellipse((cx - rx, cy - S * 0.82 - S * 0.17, cx + rx, cy - S * 0.82 + S * 0.17), fill=(245, 245, 248, 255))
        d.ellipse((cx - rx * 0.86, cy - S * 0.82 - S * 0.13, cx + rx * 0.86, cy - S * 0.82 + S * 0.13), fill=(70, 42, 28, 255))
        d.arc((cx + rx - S * 0.18, cy - S * 0.5, cx + rx + S * 0.55, cy + S * 0.35), 270, 90, fill=(218, 218, 224, 255), width=max(4, int(0.12 * S)))
    elif kind == "bowl":
        rx = S * 1.15
        d.ellipse((cx - rx, cy - S * 0.45 - S * 0.25, cx + rx, cy - S * 0.45 + S * 0.25), fill=(236, 236, 242, 255))
        d.ellipse((cx - rx * 0.93, cy - S * 0.45 - S * 0.21, cx + rx * 0.93, cy - S * 0.45 + S * 0.21), fill=(200, 188, 170, 255))
        d.ellipse((cx - rx * 0.8, cy - S * 0.45 - S * 0.14, cx + rx * 0.8, cy - S * 0.45 + S * 0.19), fill=(232, 220, 196, 255))
    elif kind == "book":
        x0, x1 = cx + 0.72 * S, cx + 0.79 * S
        d.rectangle((x0, cy - 0.97 * S, x1, cy + 0.97 * S), fill=(244, 238, 222, 255))
        for i in range(1, 6):
            yy = cy - 0.97 * S + i * 0.32 * S
            d.line((x0, yy, x1, yy), fill=(200, 192, 170, 255), width=max(1, int(0.012 * S)))
        gold = (214, 178, 80, 255)
        d.rectangle((cx - 0.5 * S, cy - 0.62 * S, cx + 0.5 * S, cy - 0.5 * S), fill=gold)
        d.rectangle((cx - 0.34 * S, cy - 0.38 * S, cx + 0.34 * S, cy - 0.32 * S), fill=gold)
        d.rectangle((cx - 0.42 * S, cy + 0.72 * S, cx + 0.42 * S, cy + 0.76 * S), fill=gold)
    elif kind == "cupcake":
        cols = [(255, 90, 120), (90, 170, 255), (255, 214, 60), (120, 220, 130), (255, 255, 255)]
        for _ in range(26):
            y = rng.uniform(-0.1, 0.62)
            Rm = _cup_R(y)
            x = rng.uniform(-0.8, 0.8) * Rm
            a = rng.uniform(0, math.pi)
            dx, dy = math.cos(a) * 0.05 * S, math.sin(a) * 0.05 * S
            px, py = cx + x * S, cy - y * S
            d.line((px - dx, py - dy, px + dx, py + dy), fill=rng.choice(cols) + (255,), width=max(2, int(0.025 * S)))
