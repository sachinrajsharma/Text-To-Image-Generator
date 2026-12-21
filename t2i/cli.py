"""Command line: t2i prompt | generate | pick | rate | stats | export | merge | count"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from .engine import DIMENSIONS
from .studio import Studio


def _fixed(args) -> dict:
    fixed = {}
    for item in args.set or []:
        if "=" not in item:
            raise SystemExit(f"--set expects dimension=value, got {item!r}")
        k, v = item.split("=", 1)
        fixed[k] = v
    if getattr(args, "aspect", None):
        fixed["aspect_ratio"] = args.aspect
    return fixed


def cmd_count(st: Studio, args) -> None:
    print(f"{st.engine.total_combinations():,} unique prompt configurations")
    for d, n in st.engine.dimension_sizes().items():
        print(f"  {d:30s} {n}")


def cmd_prompt(st: Studio, args) -> None:
    for sel, seed in st.candidates(args.idea, args.n, args.seed, args.domain, _fixed(args)):
        pos, neg = st.engine.to_prompt(sel, args.idea)
        print(f"[seed {seed}] {pos}\n   avoid: {neg}\n")


def cmd_generate(st: Studio, args) -> None:
    recs = st.generate(args.idea, n=args.n, backend=args.backend, profile=args.profile, out_dir=args.out,
                       seed=args.seed, domain=args.domain, fixed=_fixed(args), model=args.model, steps=args.steps)
    for r in recs:
        print(f"{r['id']:10s} {r['path']}  ({r['seconds']}s)")
    batch = recs[0]["batch"]
    print(f"\nTeach it what you like (this is what makes it better over time):")
    print(f"  t2i pick {batch} <number of the best one>      # e.g. t2i pick {batch} 2")
    print(f"  t2i rate {batch}-1 <1-5>                       # rate a single image")


def cmd_pack(st: Studio, args) -> None:
    from . import photopack
    if args.action == "install":
        if not args.source:
            raise SystemExit("usage: t2i pack install <folder-or-zip>")
        print("installed pack:", photopack.install_pack(args.source, st.home))
        return
    if args.action == "get":
        try:
            packs = photopack.available()
        except Exception as e:   # no network, wrong URL, ...
            raise SystemExit(f"could not reach the pack list: {e}")
        if not args.source:
            print("packs you can download (t2i pack get <name>, or: t2i pack get all):")
            for name, m in packs.items():
                print(f"  {name:10s} {m['photos']:3d} photos, {m['subjects']:2d} subjects, {m['bytes'] / 1e6:4.1f} MB")
            return
        names = list(packs) if args.source == "all" else [args.source]
        for name in names:
            try:
                print(f"downloading {name} ...", flush=True)
                photopack.fetch_pack(name, st.home)
                print(f"installed pack: {name}")
            except Exception as e:
                raise SystemExit(f"could not get {name!r}: {e}")
        return
    index = photopack.summary(st.home)
    if not index:
        print("no photo packs installed. Make one with tools/make_photo_pack.py, then: t2i pack install <folder-or-zip>")
        return
    print("photo packs cover:")
    for subject, n in index.items():
        print(f"  {subject:12s} {n} photo{'s' if n != 1 else ''}")
    print("more photos per subject: t2i pack get      (lists the free downloads)")


def cmd_pick(st: Studio, args) -> None:
    n = st.pick(args.batch, args.winner)
    print(f"learned from {n} images. Next generations will lean toward batch {args.batch} image {args.winner}.")


def cmd_rate(st: Studio, args) -> None:
    st.rate(args.id, args.rating)
    print("thanks, learned.")


def cmd_stats(st: Studio, args) -> None:
    L = st.learner
    print(f"feedback events recorded: {L.state['feedback_events']}")
    if not L.state["feedback_events"]:
        print("Nothing learned yet. Generate, then run `t2i pick` or `t2i rate`.")
        return
    for dim in st.engine.dims:
        rows = L.top(dim, args.domain, 3)
        if rows:
            print(f"\n{dim}")
            for v, mean, n in rows:
                print(f"  {mean:5.2f}  {v}  (evidence {n:.1f})")


def cmd_export(st: Studio, args) -> None:
    data = st.learner.export_counts()
    Path(args.file).write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    print(f"wrote {args.file}: counts only, no prompts or images. Safe to share via a pull request.")


def cmd_merge(st: Studio, args) -> None:
    data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    n = st.learner.merge_counts(data)
    st.learner.save()
    print(f"merged {n} cells")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="t2i", description="Self-learning, CPU-friendly text to image generator")
    p.add_argument("--home", help="where learned data lives (default ~/.t2i or $T2I_HOME)")
    p.add_argument("--no-learn", action="store_true", help="ignore learned preferences (pure random)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("idea", nargs="?", default="", help='what you want, e.g. "bakery logo"')
        sp.add_argument("-n", type=int, default=4, help="candidates to make (default 4)")
        sp.add_argument("--seed", type=int)
        sp.add_argument("--domain", help="force a domain, e.g. brand_logo_concept")
        sp.add_argument("--set", action="append", metavar="DIM=VALUE", help="pin a dimension")
        sp.add_argument("--aspect", help="e.g. 16:9")

    sp = sub.add_parser("prompt", help="print assembled prompts only"); common(sp); sp.set_defaults(fn=cmd_prompt)
    sp = sub.add_parser("generate", help="make images"); common(sp)
    sp.add_argument("--backend", choices=["auto", "photo", "procedural", "diffusion"], default="auto",
                    help="auto = a stored photo if a pack covers the subject, else the procedural renderer")
    sp.add_argument("--profile", default="cpu_ultra_light")
    sp.add_argument("--out", default="output")
    sp.add_argument("--model", default="sd-turbo", help="diffusion model: sd-turbo, sdxl-turbo, sd15 or a hub id")
    sp.add_argument("--steps", type=int)
    sp.set_defaults(fn=cmd_generate)
    sp = sub.add_parser("pack", help="list, install or download photo packs")
    sp.add_argument("action", choices=["list", "install", "get"], nargs="?", default="list"); sp.add_argument("source", nargs="?")
    sp.set_defaults(fn=cmd_pack)
    sp = sub.add_parser("pick", help="tell it which image in a batch was best"); sp.add_argument("batch")
    sp.add_argument("winner", type=int); sp.set_defaults(fn=cmd_pick)
    sp = sub.add_parser("rate", help="rate one image 1-5"); sp.add_argument("id")
    sp.add_argument("rating", type=int); sp.set_defaults(fn=cmd_rate)
    sp = sub.add_parser("stats", help="what it has learned"); sp.add_argument("--domain"); sp.set_defaults(fn=cmd_stats)
    sp = sub.add_parser("export", help="write shareable counts"); sp.add_argument("file", nargs="?", default="my_learning.json")
    sp.set_defaults(fn=cmd_export)
    sp = sub.add_parser("merge", help="add someone else's counts"); sp.add_argument("file"); sp.set_defaults(fn=cmd_merge)
    sp = sub.add_parser("count", help="size of the prompt space"); sp.set_defaults(fn=cmd_count)

    args = p.parse_args(argv)
    st = Studio(home=args.home, learn=not args.no_learn)
    try:
        args.fn(st, args)
    except (KeyError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
