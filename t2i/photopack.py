"""Photo packs: real photographs, generated once on a fast machine and shipped as small JPEGs.

A pack is a folder with `manifest.json` and the image files:

    {"name": "starter", "size": 512,
     "photos": [{"subject": "croissant", "file": "croissant_1.jpg", "prompt": "...", "model": "sd-turbo", "steps": 4}]}

When your idea names a subject that a pack covers, the generator returns one of its photos in milliseconds
instead of drawing the subject. Anything not covered falls back to the procedural renderer, so a pack only
ever adds quality. Make packs with `tools/make_photo_pack.py` (needs a GPU or a recent CPU, once), install
them with `t2i pack install <folder-or-zip>`.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from PIL import Image

BUNDLED = Path(__file__).parent / "data" / "photos"


def pack_dirs(home: Path | None = None) -> list:
    dirs = [BUNDLED] if (BUNDLED / "manifest.json").exists() else []
    if home is not None:
        root = Path(home) / "packs"
        if root.is_dir():
            dirs += sorted(p for p in root.iterdir() if (p / "manifest.json").exists())
    return dirs


def load_index(home: Path | None = None) -> dict:
    """subject -> list of (pack_dir, photo entry), skipping entries whose file is missing."""
    index: dict = {}
    for d in pack_dirs(home):
        try:
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        except ValueError:
            continue
        for e in man.get("photos", []):
            if (d / e.get("file", "")).is_file() and e.get("subject"):
                index.setdefault(e["subject"].lower(), []).append((d, e))
    return index


# everyday words that mean one of the photo subjects
SYNONYMS = {
    "fries": "french fries", "hamburger": "burger", "cheeseburger": "burger", "doughnut": "donut",
    "latte": "coffee", "cappuccino": "coffee", "espresso": "coffee", "chai": "masala chai", "tea": "masala chai",
    "juice": "orange juice", "wine": "red wine", "shake": "milkshake", "gelato": "ice cream", "icecream": "ice cream",
    "cake": "chocolate cake", "noodles": "ramen", "taco": "tacos", "cookie": "cookies", "pancake": "pancakes",
    "pie": "apple pie", "waffle": "waffles", "macaron": "macarons", "macaroon": "macarons", "cinnamon bun": "cinnamon roll",
    "jamun": "gulab jamun", "rice pudding": "kheer", "pudding": "kheer", "melon": "watermelon", "berries": "blueberries",
}


def _forms(w: str):
    """The word, simple singular and plural forms of it, and the synonym of each."""
    base = [w]
    if w.endswith("ies"):
        base.append(w[:-3] + "y")
    if w.endswith("y"):
        base.append(w[:-1] + "ies")
    if w.endswith("es"):
        base.append(w[:-2])
    base.append(w[:-1] if w.endswith("s") else w + "s")
    for b in base:
        yield b
        yield SYNONYMS.get(b, b)


def find_subject(text: str, subjects) -> str | None:
    try:
        from .objects import ALIASES
    except ImportError:
        ALIASES = {}
    subjects = set(subjects)
    words = text.lower().replace(",", " ").replace("-", " ").split()
    for n in (3, 2):   # names made of several words first, e.g. "french fries", "masala chai"
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i + n])
            for cand in _forms(phrase):
                if cand in subjects:
                    return cand
    for w in words:
        for cand in list(_forms(w)) + [ALIASES.get(w, w)]:
            if cand in subjects:
                return cand
    return None


def cover(img: Image.Image, size: tuple) -> Image.Image:
    """Resize and centre-crop to exactly `size`, no stretching."""
    W, H = size
    k = max(W / img.width, H / img.height)
    img = img.resize((max(W, round(img.width * k)), max(H, round(img.height * k))), Image.LANCZOS)
    x, y = (img.width - W) // 2, (img.height - H) // 2
    return img.crop((x, y, x + W, y + H))


def pick(idea: str, seed: int, size: tuple, home: Path | None = None):
    """Return (image, meta) for a covered subject, else None. Different seeds give different photos."""
    index = load_index(home)
    subject = find_subject(idea, index)
    if not subject:
        return None
    pool = index[subject]
    d, entry = pool[seed % len(pool)]
    img = Image.open(d / entry["file"]).convert("RGB")
    return cover(img, size), {"subject": subject, "file": entry["file"], "pack": d.name, "model": entry.get("model")}


def install_pack(src, home: Path) -> str:
    """Copy a pack folder, or unzip a pack archive, into <home>/packs/<name>. Returns the pack name."""
    src = Path(src)
    tmp_dir = None
    if src.is_file() and src.suffix == ".zip":
        tmp_dir = Path(home) / "packs" / ".incoming"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():   # refuse paths that would escape the folder
                if n.startswith(("/", "\\")) or ".." in Path(n).parts:
                    raise ValueError(f"unsafe path in archive: {n}")
            z.extractall(tmp_dir)
        found = [p.parent for p in tmp_dir.rglob("manifest.json")]
        if not found:
            raise ValueError("no manifest.json in the archive")
        src = found[0]
    if not (src / "manifest.json").exists():
        raise ValueError(f"{src} has no manifest.json")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    name = "".join(c for c in man.get("name", src.name) if c.isalnum() or c in "-_") or "pack"
    dest = Path(home) / "packs" / name
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)
    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return name


def summary(home: Path | None = None) -> dict:
    return {s: len(v) for s, v in sorted(load_index(home).items())}
