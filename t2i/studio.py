"""Glue: sample -> render -> record history -> learn from feedback."""
from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path

from .engine import GENERATED_PALETTE, RENDER_ONLY, TEXT_ONLY, PromptEngine, Selection
from .learning import Learner, home_dir

try:
    from .objects import detect_object
except ImportError:   # numpy missing: objects unavailable, abstract renderer still works
    def detect_object(text):
        return None

# Dimensions the object renderer ignores, so feedback on object images must not teach them.
OBJECT_IGNORED = {"visual_style_and_medium", "camera_and_optics", "texture_and_material", "symmetry",
                  "detail_level", "motif", "era_finish", "quality_boost"}

# How a rating becomes a reward. 3 is neutral-ish, 1 is a clear dislike.
RATING_TO_REWARD = {1: 0.0, 2: 0.2, 3: 0.5, 4: 0.8, 5: 1.0}
LOSER_REWARD = 0.3     # non-picked candidates are a weak negative, not a hard one


def skipped_dims(rec: dict) -> set:
    """Dimensions that did not influence this image, so feedback must not teach about them."""
    if rec.get("backend") == "photo":   # a stored photo: only the subject and the crop shape mattered
        from .engine import DIMENSIONS
        return set(DIMENSIONS) - {"domain_and_use_case", "aspect_ratio"}
    skip = set(TEXT_ONLY) if rec.get("backend") == "procedural" else set(RENDER_ONLY)
    if rec.get("object"):
        skip |= OBJECT_IGNORED
    if rec["values"].get("color_palette") != "custom_generated":
        skip |= GENERATED_PALETTE
    return skip


class Studio:
    def __init__(self, home: Path | None = None, params_path=None, learn: bool = True):
        self.home = Path(home) if home else home_dir()
        self.engine = PromptEngine(params_path)
        self.learner = Learner(self.home)
        self.learn = learn
        self.history_path = self.home / "history.jsonl"

    # ---- history (local only) ---------------------------------------------
    def _append(self, rec: dict) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def _records(self) -> list:
        if not self.history_path.exists():
            return []
        out = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    def find(self, image_id: str) -> dict | None:
        found = None
        for rec in self._records():
            if rec.get("type") == "image" and rec["id"] == image_id:
                found = rec
        return found

    def rated(self, image_id: str) -> bool:
        return any(r.get("type") == "feedback" and r["id"] == image_id for r in self._records())

    # ---- generation -----------------------------------------------------------
    def candidates(self, idea: str, n: int, seed: int | None, domain: str | None = None,
                   fixed: dict | None = None) -> list:
        base_seed = seed if seed is not None else random.randrange(1, 2**31)
        domain = domain or self.engine.detect_domain(idea)
        out = []
        for k in range(n):
            rng = random.Random(base_seed + k * 7919)
            sel = self.engine.sample(rng, self.learner if self.learn else None, domain, fixed)
            out.append((sel, base_seed + k))
        return out

    def generate(self, idea: str, n: int = 4, backend: str = "auto", profile: str = "cpu_ultra_light",
                 out_dir: str | Path = "output", seed: int | None = None, domain: str | None = None,
                 fixed: dict | None = None, model: str = "sd-turbo", steps: int | None = None) -> list:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        batch = uuid.uuid4().hex[:6]
        results = []
        for k, (sel, s) in enumerate(self.candidates(idea, n, seed, domain, fixed), start=1):
            positive, negative = self.engine.to_prompt(sel, idea)
            size = self.engine.size_for(profile, sel.values["aspect_ratio"])
            t0 = time.time()
            obj = None
            photo = None
            if backend in ("auto", "photo"):
                from . import photopack
                hit = photopack.pick(idea, s, size, self.home)
                if hit:
                    img, photo = hit
                elif backend == "photo":
                    raise ValueError(f"no photo in any installed pack matches {idea!r}; see `t2i pack list`")
            if photo:
                backend_used = "photo"
            elif backend in ("auto", "procedural"):
                backend_used = "procedural"
                obj = detect_object(idea)
                if obj:   # a nameable subject: draw it in 3D, styled by the same parameters
                    from .objects import render_object
                    img = render_object(obj, sel.values, size, seed=s)
                else:
                    from .procedural import render
                    img = render(sel.values, size, seed=s)
            elif backend == "diffusion":
                backend_used = "diffusion"
                from .diffusion import generate as dgen
                img = dgen(positive, negative, size, s, model=model, steps=steps)
            else:
                raise ValueError(f"unknown backend {backend!r}")
            image_id = f"{batch}-{k}"
            path = out_dir / f"{image_id}.png"
            img.save(path, optimize=True)
            rec = {"type": "image", "id": image_id, "batch": batch, "time": int(time.time()),
                   "idea": idea, "values": sel.values, "negatives": sel.negatives, "seed": s,
                   "backend": backend_used, "object": obj, "photo": photo, "profile": profile, "path": str(path),
                   "prompt": positive, "negative_prompt": negative, "seconds": round(time.time() - t0, 2)}
            self._append(rec)
            results.append(rec)
        return results

    # ---- learning ---------------------------------------------------------------
    def rate(self, image_id: str, rating: int) -> dict:
        rec = self.find(image_id)
        if not rec:
            raise KeyError(f"no image with id {image_id}")
        if rating not in RATING_TO_REWARD:
            raise ValueError("rating must be 1-5")
        if self.rated(image_id):
            raise ValueError(f"{image_id} was already rated")
        self.learner.reward(rec["values"], RATING_TO_REWARD[rating], skip=skipped_dims(rec))
        self.learner.save()
        self._append({"type": "feedback", "id": image_id, "rating": rating, "time": int(time.time())})
        return rec

    def pick(self, batch: str, winner: int) -> int:
        """Pairwise feedback: winner is a strong positive, the rest a weak negative."""
        imgs = [r for r in self._records() if r.get("type") == "image" and r["batch"] == batch]
        if not imgs:
            raise KeyError(f"no batch {batch}")
        win_id = f"{batch}-{winner}"
        if win_id not in {r["id"] for r in imgs}:
            raise ValueError(f"batch {batch} has no image {winner}")
        n = 0
        for r in imgs:
            if self.rated(r["id"]):
                continue
            is_win = r["id"] == win_id
            self.learner.reward(r["values"], 1.0 if is_win else LOSER_REWARD, skip=skipped_dims(r))
            self._append({"type": "feedback", "id": r["id"], "rating": 5 if is_win else 2, "time": int(time.time())})
            n += 1
        self.learner.save()
        return n
