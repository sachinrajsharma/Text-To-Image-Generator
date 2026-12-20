# Contributing

## Share what your copy learned (easiest, no code)

1. Use the generator for a while and give feedback with `t2i pick` / `t2i rate`.
2. `t2i export my_learning.json`. It contains counts per style/palette/etc. only, never your prompts or images.
   Open it and check.
3. Add it as `community/<your-handle>.json` in a pull request.

Maintainers review the file, then run `t2i --home <tmp> merge` on it and copy the resulting
`learned.json` over `t2i/data/community_prior.json`. Each file's per-cell influence is capped at 50.

## Code

- Python 3.9+, Pillow only for the core. Keep it CPU-friendly and low-RAM.
- `python -m unittest discover -s tests -t .` must pass.
- New renderer families go in `t2i/procedural.py` and must stay deterministic for a given seed.
