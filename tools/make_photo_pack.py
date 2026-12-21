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
FOOD = {
    "pizza": "a freshly baked pepperoni pizza with melted cheese",
    "burger": "a juicy cheeseburger with lettuce, tomato and a sesame bun",
    "sandwich": "a toasted club sandwich cut in half",
    "pasta": "a plate of spaghetti with tomato sauce and basil",
    "sushi": "a set of fresh salmon and tuna sushi rolls",
    "salad": "a fresh green salad with tomatoes, cucumber and olives",
    "soup": "a bowl of hot creamy tomato soup with a swirl of cream",
    "steak": "a grilled steak with grill marks and herbs",
    "fried chicken": "crispy golden fried chicken pieces",
    "french fries": "a serving of crispy golden french fries",
    "tacos": "three loaded street tacos with fresh toppings",
    "ramen": "a steaming bowl of ramen with egg and noodles",
    "biryani": "a plate of fragrant chicken biryani with saffron rice and raita",
    "dosa": "a long thin golden crispy dosa, a South Indian rice crepe, folded on a banana leaf with coconut chutney and sambar in small steel bowls",
    "samosa": "crispy golden samosas with green chutney",
    "pancakes": "a stack of fluffy pancakes with maple syrup and berries",
    "donut": "a glazed donut with sprinkles",
    "chocolate cake": "a slice of rich chocolate cake with ganache",
    "ice cream": "two scoops of ice cream in a cone",
    "cookies": "freshly baked chocolate chip cookies",
    "bread": "a rustic loaf of crusty sourdough bread, sliced",
}
DRINKS = {
    "coffee": "a cup of cappuccino with latte art and steam",
    "masala chai": "a glass cup of hot masala chai with spices",
    "orange juice": "a tall glass of fresh orange juice with ice",
    "smoothie": "a thick berry smoothie in a glass with a straw",
    "milkshake": "a chocolate milkshake with whipped cream and a cherry",
    "cocktail": "a colourful cocktail in a glass with ice and a garnish",
    "beer": "a cold glass of golden beer with foam",
    "red wine": "a glass of red wine beside a bottle",
    "lemonade": "a glass of iced lemonade with lemon slices and mint",
}
DESSERTS = {
    "cheesecake": "a slice of creamy New York cheesecake with strawberry sauce",
    "brownie": "a stack of fudgy chocolate brownies with a dusting of cocoa",
    "tiramisu": "a square slice of tiramisu dusted with cocoa powder",
    "macarons": "a row of colourful French macarons in pastel shades",
    "waffles": "golden Belgian waffles with fresh berries and syrup",
    "apple pie": "a golden lattice apple pie with a slice taken out",
    "cinnamon roll": "a warm cinnamon roll with white icing",
    "gulab jamun": "gulab jamun, round Indian sweets soaked in syrup, in a small bowl",
    "jalebi": "a plate of orange crispy jalebi, Indian spiral sweets in syrup",
    "kheer": "a bowl of creamy Indian rice pudding kheer with nuts and saffron",
}
FRUITS = {
    "strawberry": "a handful of ripe red strawberries with green leaves",
    "grapes": "a bunch of fresh purple grapes",
    "watermelon": "a wedge of juicy red watermelon with seeds",
    "mango": "a ripe golden mango, whole and sliced",
    "pineapple": "a fresh whole pineapple with a cut slice",
    "pomegranate": "a split pomegranate showing red seeds",
    "cherries": "a pile of glossy red cherries with stems",
    "kiwi": "kiwi fruit, whole and halved showing green flesh",
    "papaya": "a halved ripe papaya with orange flesh and black seeds",
    "blueberries": "a bowl of fresh blueberries",
}
INDIAN = {
    "butter chicken": "a bowl of creamy orange butter chicken curry with a swirl of cream, served with naan",
    "paneer tikka": "grilled paneer tikka cubes on skewers with onions and peppers, green chutney on the side",
    "palak paneer": "a bowl of green palak paneer, spinach curry with cubes of paneer cheese",
    "chole bhature": "chole bhature, a plate of chickpea curry with two puffed fried bhatura breads and sliced onion",
    "idli": "four soft white steamed idli rice cakes with sambar and coconut chutney in steel bowls on a banana leaf",
    "vada pav": "vada pav, an Indian street food burger with a fried potato patty in a soft bun with red and green chutney",
    "pav bhaji": "pav bhaji, a plate of spiced mashed vegetable curry with butter on top and buttered bread rolls",
    "naan": "freshly baked garlic naan bread with butter and coriander, in a basket",
    "dal makhani": "a bowl of creamy dark dal makhani lentil curry with a swirl of cream and butter",
    "rajma chawal": "rajma chawal, a plate of red kidney bean curry with steamed white rice",
    "aloo paratha": "a golden aloo paratha flatbread with a pat of butter, with yogurt and pickle",
    "pani puri": "pani puri, crisp hollow puris filled with spiced water, served on a plate",
    "dhokla": "soft yellow square dhokla, steamed Gujarati snack, with green chutney and mustard seeds",
    "tandoori chicken": "red tandoori chicken legs with char marks, lemon wedges and sliced onion",
    "rasmalai": "rasmalai, soft cheese discs in creamy saffron milk topped with pistachios",
    "kulfi": "a stick of creamy kulfi Indian ice cream with pistachios",
    "gajar halwa": "a bowl of orange gajar halwa, Indian carrot pudding, with nuts",
    "thali": "an Indian thali, a round steel plate with small bowls of curries, dal, rice, roti and salad",
    "pakora": "golden crispy vegetable pakora fritters with mint chutney",
    "lassi": "a tall glass of creamy mango lassi with a pinch of saffron",
}
PRODUCTS = {
    "laptop": "a modern silver laptop, open, with a bright screen",
    "smartphone": "a modern black smartphone lying flat, screen on",
    "headphones": "a pair of black over-ear wireless headphones",
    "sneakers": "a pair of clean white running sneakers",
    "wristwatch": "a classic stainless steel wristwatch with a leather strap",
    "backpack": "a navy blue canvas backpack",
    "sunglasses": "a pair of black sunglasses",
    "perfume bottle": "an elegant glass perfume bottle with a gold cap",
    "handbag": "a tan leather handbag",
    "camera": "a vintage black and silver film camera",
    "water bottle": "a stainless steel insulated water bottle",
    "desk lamp": "a modern minimalist desk lamp, switched on",
    "potted plant": "a green leafy houseplant in a white ceramic pot",
    "candle": "a lit scented candle in a glass jar",
    "soap": "a stack of handmade natural soap bars wrapped in paper",
    "skincare cream": "a white jar of skincare face cream with the lid beside it",
    "wallet": "a brown leather wallet",
    "keyboard": "a white wireless computer keyboard",
    "gold ring": "a gold ring with a small diamond",
    "leather boots": "a pair of brown leather boots",
}
FLOWERS = {
    "rose": "a bouquet of fresh red roses with dew drops",
    "sunflower": "a bright yellow sunflower with a dark centre",
    "tulip": "a bunch of colourful tulips",
    "lotus": "a pink lotus flower in bloom",
    "marigold": "a bunch of orange marigold flowers",
    "orchid": "a white and purple orchid on a stem",
    "daisy": "white daisies with yellow centres",
    "lavender": "a bunch of purple lavender flowers",
    "hibiscus": "a red hibiscus flower in bloom",
    "jasmine": "small white jasmine flowers on a green stem",
}
GROUPS = {"objects": list(SUBJECTS), "food": list(FOOD), "drinks": list(DRINKS),
          "desserts": list(DESSERTS), "fruits": list(FRUITS), "indian": list(INDIAN),
          "products": list(PRODUCTS), "flowers": list(FLOWERS)}
SUBJECTS.update(FOOD); SUBJECTS.update(DRINKS); SUBJECTS.update(DESSERTS); SUBJECTS.update(FRUITS)
SUBJECTS.update(INDIAN); SUBJECTS.update(PRODUCTS); SUBJECTS.update(FLOWERS)
# each variant is a lighting / setting, so repeated requests do not look the same
VARIANTS = [
    "on a light wooden table, soft natural window light, close-up",
    "on a dark rustic wooden table, moody side lighting, close-up",
    "on a clean white seamless backdrop, soft studio light",
    "on a rustic kitchen counter, warm morning light, shallow depth of field",
    "top-down flat lay on a pastel coloured background, bright even light",
    "on a marble surface, elegant, soft shadows, restaurant style",
]
STYLE = "professional food and product photograph, ultra detailed, sharp focus, realistic texture, 85mm lens"
NEGATIVE = "text, watermark, logo, blurry, cartoon, illustration, 3d render, painting, deformed, extra objects"

MODELS = {"sd-turbo": ("stabilityai/sd-turbo", 4, 0.0), "sdxl-turbo": ("stabilityai/sdxl-turbo", 4, 0.0)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="photos")
    ap.add_argument("--group", choices=["objects", "food", "drinks", "desserts", "fruits", "indian", "products", "flowers", "all"], help="a ready-made subject list")
    ap.add_argument("--phrase", help="prompt wording to use for a single subject, e.g. --subjects dosa --phrase \"a golden dosa\"")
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
    if a.subjects:
        subjects = [s.strip() for s in a.subjects.split(",")]
    elif a.group and a.group != "all":
        subjects = GROUPS[a.group]
    else:
        subjects = list(SUBJECTS) if a.group == "all" else GROUPS["objects"]

    for subj in subjects:
        phrase = a.phrase if (a.phrase and len(subjects) == 1) else SUBJECTS.get(subj, subj)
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
