"""Prompt engine: turns the parameter arrays into deterministic, learnable prompts."""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "prompt_parameters.json"

# Order matches the assembly template; aspect_ratio is a dimension too.
DIMENSIONS = [
    "domain_and_use_case",
    "visual_style_and_medium",
    "composition_and_framing",
    "camera_and_optics",
    "lighting_and_atmosphere",
    "color_palette",
    "texture_and_material",
    "environment_and_background",
    "mood_and_tone",
    "aspect_ratio",
    # v2 controls. Optional: a parameter file without them still works.
    "palette_hue",
    "palette_harmony",
    "palette_tone",
    "detail_level",
    "contrast_level",
    "grain_level",
    "symmetry",
    "motif",
    "era_finish",
    "quality_boost",
]
REQUIRED = DIMENSIONS[:10]

# Which dimensions can influence which backend. Used so feedback only teaches
# the engine about things that actually changed the image the user rated.
TEXT_ONLY = {"motif", "era_finish", "quality_boost"}        # words in the prompt (diffusion / external tools)
RENDER_ONLY = {"contrast_level", "grain_level", "symmetry"}  # pixel controls (procedural)
GENERATED_PALETTE = {"palette_hue", "palette_harmony", "palette_tone"}  # only when palette is custom_generated

HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "spring green",
             "cyan", "azure", "blue", "violet", "magenta", "rose"]


def hue_of(token: str) -> int:
    return int(token.split("_")[-1])


def hue_name(token: str) -> str:
    return HUE_NAMES[int(((hue_of(token) + 15) % 360) // 30)]

# Words people use that point at a domain. Matched on whole words.
DOMAIN_HINTS = {
    "software_ui_mockup": ["ui", "mockup", "interface", "wireframe"],
    "mobile_app_screen": ["mobile", "app", "phone", "ios", "android"],
    "web_hero_banner": ["hero", "banner", "website", "landing"],
    "saas_dashboard_preview": ["dashboard", "saas", "analytics"],
    "brand_logo_concept": ["logo", "brand", "emblem", "wordmark"],
    "app_icon_pack": ["icon", "icons"],
    "technical_architecture_diagram": ["architecture", "diagram", "flowchart", "system"],
    "stem_educational_illustration": ["education", "educational", "science", "stem", "lesson"],
    "mathematics_geometry_visual": ["math", "mathematics", "geometry", "triangle", "circle", "algebra"],
    "physics_lab_diagram": ["physics", "pendulum", "circuit", "optics"],
    "chemistry_molecular_model": ["chemistry", "molecule", "molecular", "atom"],
    "product_photography": ["product", "bottle", "watch", "sneaker"],
    "ecommerce_catalog_shot": ["ecommerce", "catalog", "catalogue", "shop", "listing"],
    "food_and_bakery_photography": ["food", "bakery", "bread", "cake", "croissant", "pastry", "cookie"],
    "packaging_and_label_design": ["packaging", "package", "label", "box"],
    "social_media_carousel_slide": ["social", "instagram", "carousel", "post"],
    "marketing_poster_flyer": ["poster", "flyer", "marketing", "campaign"],
    "editorial_book_cover": ["book", "cover", "novel"],
    "character_concept_art": ["character", "hero", "warrior", "wizard"],
    "isometric_infographic": ["infographic", "isometric"],
    "architectural_exterior": ["building", "exterior", "facade", "architecture", "house"],
    "interior_design_render": ["interior", "room", "living", "kitchen", "bedroom"],
    "corporate_headshot_style": ["headshot", "portrait", "profile", "executive"],
    "abstract_geometric_wallpaper": ["wallpaper", "abstract", "pattern", "background"],
    "vector_mascot_illustration": ["mascot", "vector", "cartoon"],
    "medical_anatomy_schematic": ["medical", "anatomy", "organ", "heart", "skeleton"],
    "game_environment_asset": ["game", "environment", "level", "dungeon", "terrain"],
    "2d_sprite_sheet_style": ["sprite", "pixel", "2d"],
    "presentation_slide_background": ["slide", "presentation", "powerpoint", "keynote"],
    "email_header_graphic": ["email", "newsletter", "header"],
}

_WORD = re.compile(r"[a-z0-9]+")


def humanize(token: str) -> str:
    """'f_1_4_shallow_depth_of_field' -> 'f/1.4 shallow depth of field'."""
    token = re.sub(r"^f_(\d+)_(\d+)_", r"f/\1.\2 ", token)
    token = re.sub(r"^(\d+)_(\d+)_degree", r"\1.\2 degree", token)
    return token.replace("_", " ").strip()


@dataclass
class Selection:
    """One concrete choice for every dimension, plus negatives."""

    values: dict
    negatives: list = field(default_factory=list)

    def key(self) -> str:
        return "|".join(self.values[d] for d in DIMENSIONS if d in self.values)


class PromptEngine:
    def __init__(self, params_path: str | Path | None = None):
        path = Path(params_path) if params_path else DATA_FILE
        self.raw = json.loads(path.read_text(encoding="utf-8"))
        self.params = self.raw["parameters"]
        self.profiles = self.raw.get("optimization_profiles", {})
        self.template = self.raw.get("prompt_assembly_template", {})
        for d in REQUIRED:
            if d not in self.params or not self.params[d]:
                raise ValueError(f"parameter array missing or empty: {d}")
        self.dims = [d for d in DIMENSIONS if self.params.get(d)]
        self.negative_pool = list(self.params.get("negative_constraints", []))

    # ---- size of the space -------------------------------------------------
    def total_combinations(self) -> int:
        return math.prod(len(self.params[d]) for d in self.dims)

    def dimension_sizes(self) -> dict:
        return {d: len(self.params[d]) for d in self.dims}

    # ---- deterministic addressing -------------------------------------------
    def from_index(self, index: int) -> Selection:
        """Mixed-radix decode: every index in [0, total) is one unique prompt."""
        total = self.total_combinations()
        index %= total
        values = {}
        for d in reversed(self.dims):
            n = len(self.params[d])
            index, r = divmod(index, n)
            values[d] = self.params[d][r]
        return Selection({d: values[d] for d in self.dims}, self.default_negatives())

    def default_negatives(self, k: int = 5) -> list:
        base = ["blurry", "low_resolution", "watermark", "unwanted_text_artifacts", "jpeg_compression_noise"]
        base = [b for b in base if b in self.negative_pool]
        return (base or self.negative_pool)[:k]

    # ---- domain detection -----------------------------------------------------
    def detect_domain(self, idea: str) -> str | None:
        words = {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in _WORD.findall(idea.lower())}
        words |= set(_WORD.findall(idea.lower()))
        best, best_score = None, 0
        for dom in self.params["domain_and_use_case"]:
            hints = DOMAIN_HINTS.get(dom, []) + [w for w in dom.split("_") if len(w) > 3]
            score = sum(1 for h in hints if h in words)
            if score > best_score:
                best, best_score = dom, score
        return best

    # ---- sampling -----------------------------------------------------------
    def sample(self, rng: random.Random, learner=None, domain: str | None = None,
               fixed: dict | None = None) -> Selection:
        """Pick a value per dimension. With a learner, use Thompson sampling."""
        fixed = dict(fixed or {})
        if domain:
            fixed["domain_and_use_case"] = domain
        values = {}
        for d in self.dims:
            if d in fixed and fixed[d] in self.params[d]:
                values[d] = fixed[d]
            elif learner is not None:
                values[d] = learner.choose(d, self.params[d], values.get("domain_and_use_case"), rng)
            else:
                values[d] = rng.choice(self.params[d])
        return Selection(values, self.default_negatives())

    # ---- text -------------------------------------------------------------------
    def to_prompt(self, sel: Selection, idea: str = "") -> tuple:
        """Return (positive, negative) strings."""
        raw = sel.values
        v = {k: humanize(x) if k != "aspect_ratio" else x for k, x in raw.items() if k in REQUIRED}
        if raw.get("color_palette") == "custom_generated" and "palette_hue" in raw:
            v["color_palette"] = (f"{humanize(raw['palette_tone'])} {hue_name(raw['palette_hue'])} "
                                  f"{humanize(raw['palette_harmony'])} colour scheme")
        fmt = self.template.get("format_string") or (
            "{domain_and_use_case}, {visual_style_and_medium}, {composition_and_framing}, "
            "{camera_and_optics}, {lighting_and_atmosphere}, {color_palette}, {texture_and_material}, "
            "set in {environment_and_background}, mood: {mood_and_tone}, aspect ratio {aspect_ratio}"
        )
        body = fmt.format(**v)
        head = [idea.strip()] if idea.strip() else []
        if raw.get("motif"):
            head.append(humanize(raw["motif"]))
        extras = [humanize(raw[k]) for k in ("era_finish", "detail_level", "contrast_level", "quality_boost")
                  if raw.get(k)]
        positive = ", ".join(head + [body] + extras)
        negative = ", ".join(humanize(n) for n in sel.negatives)
        return positive, negative

    # ---- profiles -----------------------------------------------------------
    def profile(self, name: str) -> dict:
        if name not in self.profiles:
            raise KeyError(f"unknown profile {name!r}; choose from {sorted(self.profiles)}")
        return self.profiles[name]

    def size_for(self, profile: str, aspect: str) -> tuple:
        """Pixel size: long side from the profile, snapped to multiples of 8."""
        res = self.profile(profile).get("recommended_resolution", "512x512")
        long_side = max(int(x) for x in res.lower().split("x"))
        a, b = (int(x) for x in aspect.split(":"))
        if a >= b:
            w, h = long_side, long_side * b / a
        else:
            h, w = long_side, long_side * a / b
        snap = lambda n: max(64, int(round(n / 8)) * 8)
        return snap(w), snap(h)
