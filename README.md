# Text-To-Image-Generator

A small, **self-learning** image generator built for people without a GPU or a big machine.
It runs on a plain CPU with under 8 GB of RAM, and it gets better the more it is used.

![dashboard](docs/dashboard.jpg)

| | | |
|---|---|---|
| ![logo](docs/logo.jpg) | ![isometric](docs/isometric.jpg) | ![pixel](docs/pixel.jpg) |

*The four images above come from the procedural backend (1 to 5 seconds each on a CPU).*

![croissant](docs/croissant_diffusion.jpg)

*Prompt "a fresh croissant on a wooden table", diffusion backend, SD-Turbo, 1 step, 512x512. It took 36 minutes on a 2011 Core i7-2600 (see below).*

## What it is (and is not)

It has two parts that work together:

1. **Prompt engine** — a compact parameter file (`t2i/data/prompt_parameters.json`) with **20 dimensions and 378 values**:
   the original 10 (domain, style, composition, camera, lighting, palette, texture, environment, mood, aspect ratio)
   plus 10 added in v0.2: palette hue (24), colour harmony (8), tone (6), detail level, contrast, grain, symmetry,
   motif (60), era/finish (30) and quality boosters (25). Their combinations give **1.88 x 10^23** unique,
   reproducible prompts (`t2i count`) from about 60 KB of data and no extra hardware.
2. **Two image backends**
   - `procedural` (default): pure Pillow, no downloads, ~1-5 s per image on CPU. It turns the parameters into
     finished **design artwork**: backgrounds, hero banners, glass UI/dashboard mockups, blueprints, isometric scenes,
     pixel art, abstract and geometric compositions, studio-lit 3D scenes.
     It is a design generator, **not** a photo or character generator: ask for "bakery logo" and you get an
     on-brand abstract composition, not a drawn croissant.
   - `diffusion` (optional): real text-to-image with a distilled model (SD-Turbo by default) on CPU, for
     photographic and illustrative subjects. Needs `pip install ".[diffusion]"`. Tested end to end:
     the model cache is about 4.9 GB, a run uses about 5.5 GB of RAM, and loading takes 40 s.
     **Speed depends heavily on the CPU.** On an old Core i7-2600 (2011, no AVX2) one 512x512 image at 1 step took
     36 minutes, so the default 4 steps would take over an hour there. Newer CPUs should be much faster, but that is
     not measured here. On old hardware use the procedural backend or a smaller size (`--profile` / `--steps 1`).

## Install

```powershell
git clone https://github.com/sachinrajsharma/Text-To-Image-Generator
cd Text-To-Image-Generator
pip install .            # needs Python 3.9+ and Pillow
```

## Use

```powershell
t2i generate "bakery logo" -n 4          # 4 candidates into ./output
t2i pick  3f9a1c 2                       # image 2 of that batch was the best
t2i rate  3f9a1c-4 1                     # image 4 was bad (1 = bad ... 5 = great)
t2i generate "bakery logo" -n 4          # now leans toward what you liked
t2i stats                                # what it has learned
```

(Without installing: `python -m t2i ...` from the repo folder.)

Useful options: `--aspect 16:9`, `--profile cpu_ultra_light|cpu_standard_8gb|software_factory_batch`,
`--set color_palette=emerald_green_and_gold` (pin any dimension), `--seed 7` (reproducible),
`t2i prompt "..."` (just print the assembled prompts, to use in any other tool),
`t2i generate ... --backend diffusion --model sd-turbo`, `t2i count`.

## How the self-learning works

- Every dimension value has a score ("do people like this?") kept per domain and globally.
- Generation uses **Thompson sampling**: well-rated choices are picked more often, but untried ones still
  get a chance, so it keeps exploring instead of getting stuck.
- `pick` (best of a batch) and `rate` (1-5) are the feedback. Nothing else is needed.
- Learning is stored only as counts in `~/.t2i/learned.json` (override with `T2I_HOME`). **No prompts, no images
  and no personal data are stored in it.** Your prompts and image history stay in `~/.t2i/history.jsonl` on your machine.
- Proof it works: `python examples/simulate_learning.py` simulates a user with a hidden taste. The average quality of
  generated candidates rises from 0.37 to 0.62 over 300 rounds (pure random sits near 0.35).
  That is a simulation of the loop, not a claim about real users.

### Improving it for everyone

Learning is local by default, nothing is uploaded. To help other small users:

```powershell
t2i export my_learning.json      # counts only, safe to read before you share
```

Open a pull request adding it under `community/`. Maintainers fold reviewed files into
`t2i/data/community_prior.json` (`t2i merge` caps each file's influence so no single contributor can dominate),
and every new install starts from that shared prior. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Photo packs: real photos in milliseconds

A diffusion model makes real photographs, but it is far too slow on an old CPU (36 minutes per image on a 2011 i7).
So the heavy work is done **once, on a fast machine**, and the results ship as small JPEGs in a *photo pack*.
When your idea names a subject a pack covers, you get a real photo in about 0.1 s with no torch and no download.
Anything a pack does not cover falls back to the procedural renderer, so a pack only ever adds quality.

```powershell
t2i pack list                              # what is installed (a small starter pack, 170 photos, ships with the package)
t2i pack get                               # list the free downloads (all 559 photos, split into six packs)
t2i pack get food                          # more photos for one group: objects, food, drinks, desserts, fruits, indian
t2i pack get all                           # everything (about 47 MB)
t2i generate "a fresh croissant" -n 2      # --backend auto (default) uses a photo when one matches
t2i generate "a croissant" --backend procedural   # force the 3D renderer instead
t2i pack install photos.zip                # add a pack someone made (a folder works too)
```

**Making a pack** (once): open `notebooks/make_photo_pack.ipynb` in free Google Colab with a T4 GPU, or run
`python tools/make_photo_pack.py --out my_pack --variants 4` yourself. It makes 4 lit-and-staged photos for each of the 15
built-in subjects with SD-Turbo (about 5 to 10 minutes on a T4, not measured by me) and you can add any subjects with
`--subjects "red rose,chocolate cake"`. A pack is just `manifest.json` plus JPEGs, around 50 KB each.

Photos made with SD-Turbo fall under the Stability AI Community License (attribution and use limits in [NOTICE](NOTICE)).

The package ships a small starter pack (**170 photos, 2 per subject, about 8 MB**) so every subject works offline straight away. The full set is **559 real photos covering 85 subjects** (about 47 MB), split into six downloads in the repo's `packs/` folder, fetched with `t2i pack get <name>` (the download is checked against a sha256 in `packs/index.json`, and a damaged one is refused). The pack covers: the 15 objects, 21 foods (pizza, burger, sandwich, pasta, sushi, salad, soup, steak, fried chicken, french fries, tacos, ramen, biryani, dosa, samosa, pancakes, donut, chocolate cake, ice cream, cookies, bread) 9 drinks (coffee, masala chai, orange juice, smoothie, milkshake, cocktail, beer, red wine, lemonade), 10 desserts (cheesecake, brownie, tiramisu, macarons, waffles, apple pie, cinnamon roll, gulab jamun, jalebi, kheer) 10 fruits (strawberry, grapes, watermelon, mango, pineapple, pomegranate, cherries, kiwi, papaya, blueberries) and 20 Indian dishes (butter chicken, paneer tikka, palak paneer, chole bhature, idli, vada pav, pav bhaji, naan, dal makhani, rajma chawal, aloo paratha, pani puri, dhokla, tandoori chicken, rasmalai, kulfi, gajar halwa, thali, pakora, mango lassi). They were made with SD-Turbo on a free Colab T4 (about 0.6 s per image there). I looked at every photo and dropped 92 that were wrong, such as cylinders that were not vases, tangled dough that was not a croissant and bowls of sauce that were not a dosa. Dosa needed a different wording to work (a long "paper dosa" rolled on a banana leaf), which is why the generator has a `--phrase` option. In the full set every subject has at least 4 photos except mango (3): the model often draws mango as a melon or kiwi, so I kept only the three that look right. Among the Indian dishes the model is weakest on vada pav (it draws a burger, so only the five with a chutney-covered potato patty stayed), idli, chole bhature, rasmalai and kulfi (about 5 photos each), and strongest on dhokla, naan, rajma chawal, dal makhani, tandoori chicken and thali. Photos are stored at 512 px, so larger sizes are upscaled and look softer. Ready-made subject lists for the generator (and the five downloads): `--group objects`, `--group food`, `--group drinks`, `--group desserts`, `--group fruits`, `--group indian`. Two-word names ("french fries") and plurals or synonyms ("fries", "latte", "chai") are matched.

**Rebuilding the downloads** (maintainers): after adding photos to a full pack folder, `python tools/build_packs.py --src <full folder> --out packs --starter t2i/data/photos --per-subject 2` rewrites the six zips, `packs/index.json` and the small starter set in one go.

![starter pack](docs/photo_pack_sample.jpg)

Feedback on a photo result only teaches the subject and aspect ratio, because style settings did not affect it.

## Named objects in about a second

If your idea contains a known object (`apple, pear, orange, lemon, tomato, egg, ball, bottle, vase, mug, banana, croissant, cupcake, bowl, book`),
the procedural backend draws it as a **3D-shaded object** (diffuse + specular + rim light, floor, contact shadow and
reflection) in 0.5 to 2 seconds on a CPU, styled by the same parameters: palette sets the studio colours, lighting
sets the light direction and mood, composition places it, contrast and grain finish it.

```powershell
t2i generate "a red apple" -n 3
```

![objects](docs/objects.jpg)

Added in 0.2.1 (banana, croissant, cupcake, bowl, book), each about 0.7 to 0.9 s at 440x440:

![new objects](docs/objects_new5.jpg)

These are clean stylised renders, not photographs. For photographic realism of anything else, the diffusion backend
is the only option, and it is slow on old CPUs (see above). New objects are one small function in `t2i/objects.py`.
Needs `numpy`, which is installed automatically.

## What the v0.2 parameters do

More parameters only help if they change the result, so each one is tied to something real:

| Parameter | Procedural backend | Diffusion backend |
|---|---|---|
| palette hue / harmony / tone | builds a colour-theory palette (when palette is `custom_generated`): 24 x 8 x 6 = 1,152 extra palettes | words in the prompt |
| detail level | scales how many shapes and strokes are drawn | word in the prompt |
| contrast, grain, symmetry | applied to the pixels (mirror and kaleidoscope layouts) | not used |
| motif, era/finish, quality boosters | not used | words in the prompt (also useful for other tools via `t2i prompt`) |

![v0.2 parameter sheet](docs/v2_parameters_sheet.jpg)

*Each row changes one parameter and holds the rest fixed (procedural backend, same seed).*

Feedback only teaches the engine about parameters that actually affected the image you rated, so the extra
dimensions do not add noise to learning. Parameter files from v0.1 still work.

A note on "a million parameters": there are only 378 *values*, and a hand-written list of a million would be noise.
What grows to astronomical size is the number of distinct configurations, and that is what produces variety.

## Make it yours

Edit `t2i/data/prompt_parameters.json`: add styles, palettes, domains. Unknown palette and style names still render
(palettes are derived from the name; styles fall back to the geometric family). More keywords for domain
detection live in `t2i/engine.py` (`DOMAIN_HINTS`).

## Tests

```powershell
python -m unittest discover -s tests -t .
```

## License

The code is MIT. See [LICENSE](LICENSE).

The bundled photos (and any photo pack you make) are images generated with Stability AI's SD-Turbo, so they carry the
Stability AI Community License terms: **Powered by Stability AI**, no use of the images or model to train another
foundational generative model, and registration for commercial use of the model. The model itself is not in this repo.
See [NOTICE](NOTICE) for the full text.
