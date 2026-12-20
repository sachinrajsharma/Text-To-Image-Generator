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
}
WIDTH = {"lemon": 1.3, "tomato": 1.1, "apple": 1.05, "mug": 1.2}   # horizontal half-extent, for sizing
ALIASES = {"cup": "mug", "coffee": "mug", "football": "ball", "soccer": "ball", "basketball": "ball",
           "sphere": "ball", "globe": "ball", "tomatoes": "tomato", "apples": "apple", "pears": "pear",
           "oranges": "orange", "lemons": "lemon", "eggs": "egg", "bottles": "bottle", "vases": "vase",
           "mugs": "mug", "balls": "ball", "cups": "mug"}


def detect_object(text: str) -> str | None:
    for w in text.lower().replace(",", " ").split():
        w = ALIASES.get(w, w)
        if w in OBJECTS:
            return w
    return None


def _jitter(c, rng, amount=14):
    return np.array([min(255, max(0, v + rng.uniform(-amount, amount))) for v in c], np.float32)


def _colours(kind, rng, Y, noise, streak):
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
    Z = np.where(inside, np.sqrt(np.clip(q, 0, None)), 0.0)
    if bump:
        bn = np.array(Image.fromarray((nrng.random((H2 // 4, W2 // 4)) * 255).astype(np.uint8)).resize((W2, H2), Image.BICUBIC), np.float32) / 255
        Z = Z + bump * (bn - 0.5) * inside
    for _ in range(2):   # light smoothing so the normals have no pixel stair-steps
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
    amb = 0.12 if any(k in lighting for k in ("low_key", "chiaroscuro")) else 0.32
    diff = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    Hv = L + np.array([0, 0, 1.0])
    Hv = Hv / np.linalg.norm(Hv)
    spec = np.clip(nx * Hv[0] + ny * Hv[1] + nz * Hv[2], 0, 1) ** shin
    rim = np.clip(1 - nz, 0, 1) ** 2.5
    rim_k = 0.9 if ("rim" in lighting or "backlit" in lighting) else 0.3

    noise = np.array(Image.fromarray((nrng.random((H2 // 6, W2 // 6)) * 255).astype(np.uint8)).resize((W2, H2), Image.BICUBIC), np.float32) / 255
    streak = np.array(Image.fromarray((nrng.random((8, max(2, W2 // 4))) * 255).astype(np.uint8)).resize((W2, H2), Image.BICUBIC), np.float32) / 255
    base = _colours(colkind, rng, Y, noise, streak)
    if kind == "ball":
        ang = np.arctan2(X, Z + 1e-3)
        base = np.where((np.sin(ang * 5) > 0.2)[..., None], np.array([245, 245, 245], np.float32), base)
    shade = amb + (1 - amb) * diff
    col = base * shade[..., None] + spec[..., None] * 255 * sstr * np.array([1.0, 0.97, 0.93]) \
        + rim[..., None] * rim_k * np.array([150, 150, 160]) * 0.35
    if "golden" in lighting or "candle" in lighting:
        col = col * np.array([1.06, 0.97, 0.84])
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
    ImageDraw.Draw(sh).ellipse((cx - S * 0.95, floor_line - S * 0.07, cx + S * 1.1, floor_line + S * 0.2), fill=170)
    sh = sh.filter(ImageFilter.GaussianBlur(S * 0.09))
    black = Image.new("RGBA", im.size, (20, 14, 14, 0))
    black.putalpha(sh)
    im.alpha_composite(black)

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
