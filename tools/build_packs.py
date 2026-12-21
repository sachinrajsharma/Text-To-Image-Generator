"""Split one big photo pack into small downloadable group packs plus a small starter set.

    python tools/build_packs.py --src <folder with every photo + manifest.json> --out packs \
        --starter t2i/data/photos --per-subject 2 --quality 72

It writes:
  <out>/<group>.zip   one zip per group in tools/make_photo_pack.py (objects, food, drinks, desserts, fruits),
                      with the original, unmodified JPEGs, a manifest.json and the NOTICE.txt
  <out>/index.json    name, file, photo count, size and sha256 of every zip (`t2i pack get` checks these)
  <starter>/          replaced by a small set: the first N photos of every subject, re-encoded a little smaller,
                      so the Python package stays small while `t2i pack get all` brings back everything.

Photos are never deleted from --src; run it on a copy if you want to keep the big folder around.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import make_photo_pack as m  # noqa: E402  (GROUPS: which subject belongs to which group)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with every photo and its manifest.json")
    ap.add_argument("--out", default="packs", help="where the group zips and index.json go")
    ap.add_argument("--starter", help="rebuild this folder as the small starter set (the bundled photos)")
    ap.add_argument("--per-subject", type=int, default=2, help="photos per subject in the starter set")
    ap.add_argument("--quality", type=int, default=72, help="JPEG quality for the starter photos")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    notice = (src / "NOTICE.txt") if (src / "NOTICE.txt").exists() else None
    by: dict = {}
    for p in man["photos"]:
        by.setdefault(p["subject"], []).append(p)
    for subj in by:
        by[subj].sort(key=lambda p: (len(p["file"]), p["file"]))   # name_2 before name_10

    grouped = {s for subs in m.GROUPS.values() for s in subs}
    extra = sorted(set(by) - grouped)
    groups = dict(m.GROUPS)
    if extra:
        groups["more"] = extra

    out.mkdir(parents=True, exist_ok=True)
    index = {"packs": {}}
    for g, subs in groups.items():
        photos = [p for s in subs for p in by.get(s, [])]
        if not photos:
            continue
        zpath = out / f"{g}.zip"
        meta = {"name": g, "size": man.get("size", 512), "photos": photos}
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:   # JPEGs are already compressed
            z.writestr(f"{g}/manifest.json", json.dumps(meta, indent=2))
            if notice:
                z.write(notice, f"{g}/NOTICE.txt")
            for p in photos:
                z.write(src / p["file"], f"{g}/{p['file']}")
        data = zpath.read_bytes()
        index["packs"][g] = {"file": zpath.name, "photos": len(photos), "subjects": len({p["subject"] for p in photos}),
                             "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        print(f"{g:9} {len(photos):3} photos  {len(data)/1e6:5.1f} MB")
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    if a.starter:
        dst = Path(a.starter)
        tmp = dst.with_name(dst.name + ".new")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        keep = []
        for subj, ps in by.items():
            for p in ps[: a.per_subject]:
                buf = io.BytesIO()
                Image.open(src / p["file"]).convert("RGB").save(buf, "JPEG", quality=a.quality, optimize=True)
                (tmp / p["file"]).write_bytes(buf.getvalue())
                keep.append(p)
        meta = {"name": man.get("name", "starter"), "size": man.get("size", 512), "photos": keep}
        (tmp / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if notice:
            shutil.copy(notice, tmp / "NOTICE.txt")
        if dst.resolve() != src.resolve():
            shutil.rmtree(dst, ignore_errors=True)
            tmp.rename(dst)
        else:
            raise SystemExit("--starter must not be the same folder as --src; copy --src somewhere first")
        size = sum(f.stat().st_size for f in dst.iterdir())
        print(f"starter   {len(keep):3} photos  {size/1e6:5.1f} MB  -> {dst}")


if __name__ == "__main__":
    main()
