"""Make a photo pack with a diffusion model. Run this ONCE on a machine with a GPU (a free Colab T4 is enough)
or a recent CPU, then ship or install the output folder.

    pip install torch diffusers transformers accelerate pillow
    python tools/make_photo_pack.py --out my_pack --variants 4
    python tools/make_photo_pack.py --out my_pack --subjects croissant,apple --variants 6 --resume

Then on any machine:   t2i pack install my_pack       (or zip the folder and install the zip)

The result is plain JPEGs plus manifest.json, so users never need torch or a download.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# subject -> how to describe it in the prompt
SUBJECTS = {
    "apple": "a single ripe red apple with a short stem and a leaf",
    "pear": "a single ripe green pear",
    "orange": "a single whole orange with textured peel",
    "lemon": "a single whole yellow lemon",
    "tomato": "a single ripe red tomato with a green calyx",
    "egg": "a single brown chicken egg",
    "ball": "a single leather football",
    "bottle": "a single green glass bottle",
    "vase": "a single ceramic vase",
    "mug": "a single white ceramic coffee mug with steam",
    "banana": "a single ripe yellow banana",
    "croissant": "a single freshly baked golden butter croissant with flaky layers",
    "cupcake": "a single frosted cupcake with sprinkles and a cherry",
    "bowl": "a single ceramic bowl",
    "book": "a single closed hardcover book",
}
# each variant is a lighting / setting, so repeated requests do not look the same
VARIANTS = [
    "on a light wooden table, soft natural window light",
    "on a dark slate surface, moody side lighting, dark background",
    "on a clean white seamless backdrop, soft studio light",
    "on a rustic kitchen counter, warm morning light, shallow depth of field",
    "on a pastel coloured background, bright even light",
    "on a marble surface, elegant, soft shadows",
]
STYLE = "professional food and product photograph, ultra detailed, sharp focus, realistic texture, 85mm lens"
NEGATIVE = "text, watermark, logo, blurry, cartoon, illustration, 3d render, painting, deformed, extra objects"

MODELS = {"sd-turbo": ("stabilityai/sd-turbo", 4, 0.0), "sdxl-turbo": ("stabilityai/sdxl-turbo", 4, 0.0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="photos")
    ap.add_argument("--subjects", help="comma list (default: all). Unknown names are used as the prompt text themselves.")
    ap.add_argument("--variants", type=int, default=4, help=f"photos per subject, max {len(VARIANTS)} distinct settings")
    ap.add_argument("--model", default="sd-turbo", choices=sorted(MODELS))
    ap.add_argument("--steps", type=int)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--quality", type=int, default=90, help="JPEG quality")
    ap.add_argument("--resume", action="store_true", help="skip photos that already exist")
    a = ap.parse_args()

    import torch
    from diffusers import AutoPipelineForText2Image

    hub, steps, guidance = MODELS[a.model]
    steps = a.steps or steps
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = AutoPipelineForText2Image.from_pretrained(hub, torch_dtype=torch.float16 if dev == "cuda" else torch.float32)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(dev)
    print(f"model {a.model} on {dev}, {steps} steps", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text()) if (a.resume and man_path.exists()) else {"name": a.name, "size": a.size, "photos": []}
    done = {p["file"] for p in man["photos"]}
    subjects = [s.strip() for s in a.subjects.split(",")] if a.subjects else list(SUBJECTS)

    for subj in subjects:
        phrase = SUBJECTS.get(subj, subj)
        for i in range(a.variants):
            fname = f"{subj.replace(' ', '_')}_{i + 1}.jpg"
            if fname in done and (out / fname).exists():
                continue
            seed = 1000 + i * 37
            prompt = f"{phrase}, {VARIANTS[i % len(VARIANTS)]}, {STYLE}"
            t0 = time.time()
            gen = torch.Generator("cpu").manual_seed(seed)
            img = pipe(prompt=prompt, negative_prompt=NEGATIVE if guidance > 1 else None, width=a.size, height=a.size,
                       num_inference_steps=steps, guidance_scale=guidance, generator=gen).images[0]
            img.convert("RGB").save(out / fname, quality=a.quality, optimize=True)
            man["photos"] = [p for p in man["photos"] if p["file"] != fname] + [
                {"subject": subj, "file": fname, "prompt": prompt, "model": a.model, "steps": steps, "seed": seed}]
            man_path.write_text(json.dumps(man, indent=2))   # saved after every image, so --resume works
            print(f"{fname}  {time.time() - t0:.1f}s", flush=True)
    (out / "NOTICE.txt").write_text("These images were generated with Stability AI SD-Turbo / SDXL-Turbo and are subject to the Stability AI Community License.\nPowered by Stability AI. Do not use them to train or improve a foundational generative AI model.\nSee https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md\n", encoding="utf-8")
    print(f"done: {len(man['photos'])} photos in {out}. Install with: t2i pack install {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
