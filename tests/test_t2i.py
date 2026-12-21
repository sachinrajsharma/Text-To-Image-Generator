import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from t2i import photopack
from t2i.engine import DIMENSIONS, PromptEngine
from t2i.learning import Learner
from t2i.procedural import render
from t2i.studio import Studio


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.e = PromptEngine()

    def test_space_is_huge_and_index_is_deterministic_and_unique(self):
        self.assertGreater(self.e.total_combinations(), 500_000)
        a, b = self.e.from_index(12345), self.e.from_index(12345)
        self.assertEqual(a.values, b.values)
        keys = {self.e.from_index(i).key() for i in range(5000)}
        self.assertEqual(len(keys), 5000)

    def test_prompt_contains_idea_and_humanized_values(self):
        sel = self.e.from_index(7)
        pos, neg = self.e.to_prompt(sel, "bakery logo")
        self.assertTrue(pos.startswith("bakery logo,"))
        self.assertNotIn("_", pos)
        self.assertTrue(neg)

    def test_domain_detection(self):
        self.assertEqual(self.e.detect_domain("a logo for my bakery"), "brand_logo_concept")
        self.assertEqual(self.e.detect_domain("analytics dashboard"), "saas_dashboard_preview")
        self.assertIsNone(self.e.detect_domain("zzz qqq"))

    def test_size_for_snaps_and_respects_aspect(self):
        w, h = self.e.size_for("software_factory_batch", "16:9")
        self.assertEqual((w % 8, h % 8), (0, 0))
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.05)
        w, h = self.e.size_for("cpu_ultra_light", "9:16")
        self.assertGreater(h, w)


class LearningTests(unittest.TestCase):
    def test_learner_prefers_liked_value(self):
        with tempfile.TemporaryDirectory() as d:
            e = PromptEngine()
            L = Learner(Path(d))
            good = "emerald_green_and_gold"
            sel = e.from_index(0).values
            for _ in range(40):
                v = dict(sel, color_palette=good)
                L.reward(v, 1.0)
                other = dict(sel, color_palette="sepia_vintage_paper")
                L.reward(other, 0.0)
            rng = random.Random(1)
            picks = [L.choose("color_palette", e.params["color_palette"], sel["domain_and_use_case"], rng)
                     for _ in range(300)]
            self.assertGreater(picks.count(good), 100)           # was ~15 by chance
            self.assertLess(picks.count("sepia_vintage_paper"), 15)
            self.assertGreater(len(set(picks)), 3)                # still explores

    def test_persistence_and_export_contains_no_prompt_text(self):
        with tempfile.TemporaryDirectory() as d:
            st = Studio(Path(d) / "home")
            rec = st.generate("secret client name", n=1, out_dir=Path(d) / "o", seed=3)[0]
            st.rate(rec["id"], 5)
            self.assertTrue((Path(d) / "home" / "learned.json").exists())
            reloaded = Learner(Path(d) / "home")
            self.assertEqual(reloaded.state["feedback_events"], 1)
            exported = json.dumps(reloaded.export_counts())
            self.assertNotIn("secret", exported)

    def test_pick_and_double_rating_guard(self):
        with tempfile.TemporaryDirectory() as d:
            st = Studio(Path(d) / "home")
            recs = st.generate("poster", n=3, out_dir=Path(d) / "o", seed=9)
            self.assertEqual(st.pick(recs[0]["batch"], 2), 3)
            with self.assertRaises(ValueError):
                st.rate(recs[0]["id"], 5)

    def test_merge_caps_and_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            L = Learner(Path(d))
            L.merge_counts({"version": 1, "global": {"color_palette": {"x": [9999, 0]}}, "ctx": {}})
            self.assertLessEqual(L.state["global"]["color_palette"]["x"][0], 50.0)
            with self.assertRaises(ValueError):
                L.merge_counts({"version": 99})


class RenderTests(unittest.TestCase):
    def test_render_deterministic_and_sized(self):
        e = PromptEngine()
        v = e.from_index(999).values
        a, b = render(v, (160, 90), seed=4), render(v, (160, 90), seed=4)
        self.assertEqual(a.size, (160, 90))
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_every_style_renders(self):
        e = PromptEngine()
        v = e.from_index(0).values
        for style in e.params["visual_style_and_medium"]:
            img = render(dict(v, visual_style_and_medium=style), (96, 64), seed=1)
            self.assertEqual(img.size, (96, 64))


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.e = PromptEngine()

    def test_space_exceeds_1e20_and_still_enumerable(self):
        self.assertGreater(self.e.total_combinations(), 10**20)
        self.assertEqual(self.e.from_index(10**20 + 5).values, self.e.from_index(10**20 + 5).values)
        self.assertEqual(len(self.e.from_index(1).values), len(self.e.dims))

    def test_old_parameter_file_without_v2_dims_still_works(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            raw = json.loads((Path("t2i/data/prompt_parameters.json")).read_text(encoding="utf-8"))
            for k in ("palette_hue", "palette_harmony", "palette_tone", "detail_level", "contrast_level",
                      "grain_level", "symmetry", "motif", "era_finish", "quality_boost"):
                raw["parameters"].pop(k)
            f = Path(d) / "old.json"
            f.write_text(json.dumps(raw), encoding="utf-8")
            old = PromptEngine(f)
            self.assertEqual(old.total_combinations(), 8_640_000_000_000 * 21 // 20)
            render(old.from_index(3).values, (64, 48), seed=1)

    def test_generated_palette_changes_with_hue_and_renders(self):
        from t2i.procedural import generated_palette
        self.assertNotEqual(generated_palette(0, "triadic", "vivid"), generated_palette(180, "triadic", "vivid"))
        v = dict(self.e.from_index(5).values, color_palette="custom_generated", palette_hue="hue_210",
                 palette_harmony="triadic", palette_tone="deep")
        pos, _ = self.e.to_prompt(self.e.from_index(5).__class__(v), "x")
        self.assertIn("deep azure triadic colour scheme", pos)
        render(v, (64, 48), seed=2)

    def test_mirror_symmetry_is_symmetric(self):
        v = dict(self.e.from_index(11).values, visual_style_and_medium="flat_vector_illustration", domain_and_use_case="abstract_geometric_wallpaper",
                 symmetry="mirror_horizontal", grain_level="no_grain", lighting_and_atmosphere="soft_diffused_daylight")
        img = render(v, (120, 60), seed=3)
        from PIL import ImageChops, ImageOps
        left = img.crop((0, 0, 60, 60))
        right = ImageOps.mirror(img.crop((60, 0, 120, 60)))
        diff = ImageChops.difference(left, right).getbbox()
        self.assertIsNone(diff)

    def test_feedback_skips_dims_that_did_not_affect_the_image(self):
        from t2i.studio import skipped_dims
        rec = {"backend": "procedural", "values": {"color_palette": "sepia_vintage_paper"}}
        sk = skipped_dims(rec)
        self.assertTrue({"motif", "era_finish", "quality_boost", "palette_hue"} <= sk)
        self.assertNotIn("symmetry", sk)
        rec = {"backend": "diffusion", "values": {"color_palette": "custom_generated"}}
        sk = skipped_dims(rec)
        self.assertIn("symmetry", sk)
        self.assertNotIn("palette_hue", sk)
        self.assertNotIn("motif", sk)


class ObjectTests(unittest.TestCase):
    def test_detect_object(self):
        from t2i.objects import OBJECTS, detect_object
        self.assertEqual(detect_object("a red apple on a table"), "apple")
        self.assertEqual(detect_object("coffee cup"), "mug")
        self.assertIsNone(detect_object("bakery logo"))
        self.assertGreaterEqual(len(OBJECTS), 15)
        for word, kind in (("a ripe banana", "banana"), ("butter croissants", "croissant"), ("birthday muffin", "cupcake"),
                           ("a soup bowl", "bowl"), ("an old novel", "book")):
            self.assertEqual(detect_object(word), kind)

    def test_every_object_renders_and_is_deterministic(self):
        from t2i.objects import OBJECTS, render_object
        v = PromptEngine().from_index(3).values
        for k in OBJECTS:
            a = render_object(k, v, (120, 100), seed=2)
            self.assertEqual(a.size, (120, 100))
        self.assertEqual(render_object("apple", v, (96, 80), seed=5).tobytes(),
                         render_object("apple", v, (96, 80), seed=5).tobytes())

    def test_generate_uses_object_and_feedback_ignores_style(self):
        from t2i.studio import skipped_dims
        with tempfile.TemporaryDirectory() as d:
            st = Studio(Path(d) / "h")
            rec = st.generate("a red apple", n=1, backend="procedural", out_dir=Path(d) / "o", seed=1)[0]
            self.assertEqual(rec["object"], "apple")
            self.assertIn("visual_style_and_medium", skipped_dims(rec))
            self.assertNotIn("lighting_and_atmosphere", skipped_dims(rec))


class PhotoPackTests(unittest.TestCase):
    def _make_pack(self, root, subject="durian", n=2):
        import json
        from PIL import Image
        root.mkdir(parents=True, exist_ok=True)
        photos = []
        for i in range(n):
            Image.new("RGB", (64, 48), (200, 120 + i * 40, 30)).save(root / f"{subject}_{i}.jpg")
            photos.append({"subject": subject, "file": f"{subject}_{i}.jpg"})
        (root / "manifest.json").write_text(json.dumps({"name": "t", "photos": photos}))
        return root

    def test_bundled_croissant_photo_and_fallback(self):
        from t2i import photopack
        hit = photopack.pick("a fresh croissant", 1, (320, 200))
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0].size, (320, 200))
        self.assertIsNone(photopack.pick("bakery logo", 1, (320, 200)))

    def test_install_and_variants_by_seed(self):
        from t2i import photopack
        with tempfile.TemporaryDirectory() as d:
            home = Path(d) / "home"
            pack = self._make_pack(Path(d) / "pk")
            photopack.install_pack(pack, home)
            self.assertEqual(photopack.summary(home).get("durian"), 2)
            a = photopack.pick("two durians", 0, (64, 64), home)[1]["file"]
            b = photopack.pick("two durians", 1, (64, 64), home)[1]["file"]
            self.assertNotEqual(a, b)

    def test_find_subject_multiword_plural_and_synonyms(self):
        from t2i.photopack import find_subject
        subs = {"french fries", "masala chai", "coffee", "pizza", "cookies", "ice cream", "vase"}
        self.assertEqual(find_subject("crispy french fries", subs), "french fries")
        self.assertEqual(find_subject("hot masala chai", subs), "masala chai")
        self.assertEqual(find_subject("a plate of fries", subs), "french fries")
        self.assertEqual(find_subject("two pizzas", subs), "pizza")
        self.assertEqual(find_subject("a chocolate chip cookie", subs), "cookies")
        self.assertEqual(find_subject("morning latte", subs), "coffee")
        self.assertEqual(find_subject("vanilla ice-cream", subs), "ice cream")
        self.assertEqual(find_subject("bakery logo", subs), None)

    def test_bundled_pack_covers_food_and_drinks(self):
        from t2i import photopack
        covered = photopack.summary()
        self.assertGreaterEqual(len(covered), 45)
        for idea, subject in (("crispy fries", "french fries"), ("hot masala chai", "masala chai"), ("a pepperoni pizza", "pizza"),
                              ("morning latte", "coffee"), ("chicken biryani", "biryani")):
            hit = photopack.pick(idea, 1, (160, 120))
            self.assertIsNotNone(hit, idea)
            self.assertEqual(hit[1]["subject"], subject)
            self.assertEqual(hit[0].size, (160, 120))

    def test_install_zip_rejects_unsafe_paths(self):
        import zipfile
        from t2i import photopack
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "bad.zip"
            with zipfile.ZipFile(z, "w") as zf:
                zf.writestr("../evil.txt", "x")
            with self.assertRaises(ValueError):
                photopack.install_pack(z, Path(d) / "home")

    def test_studio_auto_uses_photo_and_ignores_style_feedback(self):
        from t2i.studio import skipped_dims
        with tempfile.TemporaryDirectory() as d:
            st = Studio(Path(d) / "h")
            rec = st.generate("a fresh croissant", n=1, out_dir=Path(d) / "o", seed=1)[0]
            self.assertEqual(rec["backend"], "photo")
            self.assertNotIn("lighting_and_atmosphere", set(PromptEngine().dims) - skipped_dims(rec))
            self.assertEqual(st.generate("bakery logo", n=1, out_dir=Path(d) / "o", seed=1)[0]["backend"], "procedural")
            with self.assertRaises(ValueError):
                st.generate("a purple dragon", n=1, backend="photo", out_dir=Path(d) / "o")


class PackDownloadTests(unittest.TestCase):
    """`t2i pack get` against a local folder standing in for the repo's packs/ directory."""

    def _repo(self, root: Path, subject="durian", n=3):
        import hashlib, json, zipfile
        from PIL import Image
        src = root / "src"; src.mkdir()
        photos = []
        for i in range(n):
            Image.new("RGB", (32, 32), (10 * i, 80, 120)).save(src / f"{subject}_{i + 1}.jpg")
            photos.append({"subject": subject, "file": f"{subject}_{i + 1}.jpg", "seed": 1000 + i, "prompt": subject})
        (src / "manifest.json").write_text(json.dumps({"name": "fruity", "size": 32, "photos": photos}))
        web = root / "web"; web.mkdir()
        with zipfile.ZipFile(web / "fruity.zip", "w") as z:
            for f in src.iterdir():
                z.write(f, f"fruity/{f.name}")
        data = (web / "fruity.zip").read_bytes()
        meta = {"file": "fruity.zip", "photos": n, "subjects": 1, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        (web / "index.json").write_text(json.dumps({"packs": {"fruity": meta}}))
        return web, meta

    def test_get_installs_and_counts_photos(self):
        with tempfile.TemporaryDirectory() as t:
            web, _ = self._repo(Path(t))
            home = Path(t) / "home"; home.mkdir()
            self.assertIn("fruity", photopack.available(web.as_uri()))
            self.assertEqual(photopack.fetch_pack("fruity", home, web.as_uri()), "fruity")
            self.assertEqual(photopack.summary(home).get("durian"), 3)
            self.assertFalse((home / "packs" / ".download").exists())

    def test_bad_checksum_is_refused_and_nothing_installed(self):
        with tempfile.TemporaryDirectory() as t:
            web, meta = self._repo(Path(t))
            meta["sha256"] = "0" * 64
            (web / "index.json").write_text(json.dumps({"packs": {"fruity": meta}}))
            home = Path(t) / "home"; home.mkdir()
            with self.assertRaises(ValueError):
                photopack.fetch_pack("fruity", home, web.as_uri())
            self.assertFalse((home / "packs" / "fruity").exists())
            self.assertFalse((home / "packs" / ".download").exists())

    def test_unknown_pack_and_bad_scheme(self):
        with tempfile.TemporaryDirectory() as t:
            web, _ = self._repo(Path(t))
            with self.assertRaises(ValueError):
                photopack.fetch_pack("nope", Path(t), web.as_uri())
            with self.assertRaises(ValueError):
                photopack.available("ftp://example.com/packs/")

    def test_same_photo_in_starter_and_download_counts_once(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            a = root / "a"; a.mkdir()
            from PIL import Image
            for i in range(2):
                Image.new("RGB", (8, 8)).save(a / f"durian_{i + 1}.jpg")
            ph = [{"subject": "durian", "file": f"durian_{i + 1}.jpg", "seed": 1000 + i, "prompt": "durian"} for i in range(2)]
            (a / "manifest.json").write_text(json.dumps({"name": "dup", "photos": ph}))
            home = root / "home"; home.mkdir()
            photopack.install_pack(a, home)
            b = root / "b"; shutil.copytree(a, b)   # same seeds and prompts under another pack name
            m = json.loads((b / "manifest.json").read_text()); m["name"] = "dup2"
            (b / "manifest.json").write_text(json.dumps(m))
            photopack.install_pack(b, home)
            self.assertEqual(photopack.summary(home).get("durian"), 2)


class DessertFruitMatchTests(unittest.TestCase):
    def test_new_names_resolve(self):
        from t2i.photopack import find_subject
        subs = ["apple", "apple pie", "strawberry", "blueberries", "cherries", "gulab jamun", "macarons",
                "waffles", "cinnamon roll", "watermelon", "mango", "kiwi", "cheesecake"]
        cases = {"a slice of apple pie": "apple pie", "a red apple": "apple", "fresh strawberries": "strawberry",
                 "ripe cherry": "cherries", "blueberry": "blueberries", "some jamuns": "gulab jamun",
                 "french macaroons": "macarons", "belgian waffle": "waffles", "cinnamon rolls": "cinnamon roll",
                 "a watermelon slice": "watermelon", "mangoes": "mango", "kiwis": "kiwi"}
        for text, want in cases.items():
            self.assertEqual(find_subject(text, subs), want, text)

class IndianMatchTests(unittest.TestCase):
    def test_indian_names_resolve(self):
        from t2i.photopack import find_subject
        subs = ["butter chicken", "paneer tikka", "palak paneer", "chole bhature", "idli", "naan", "dal makhani",
                "rajma chawal", "aloo paratha", "pani puri", "tandoori chicken", "gajar halwa", "pakora", "thali",
                "chocolate cake", "biryani"]
        cases = {"a bowl of butter chicken": "butter chicken", "saag paneer": "palak paneer",
                 "chole and bhatura": "chole bhature", "idly sambar": "idli", "garlic naan": "naan",
                 "dal tadka": "dal makhani", "rajma": "rajma chawal", "an aloo paratha": "aloo paratha",
                 "golgappa": "pani puri", "tandoori chicken legs": "tandoori chicken",
                 "pakoda": "pakora", "carrot halwa": "gajar halwa", "a veg thali": "thali"}
        for text, want in cases.items():
            self.assertEqual(find_subject(text, subs), want, text)

    def test_generator_has_indian_group(self):
        import sys
        sys.path.insert(0, "tools")
        import make_photo_pack as m
        self.assertEqual(len(m.GROUPS["indian"]), 20)
        self.assertTrue(all(k in m.SUBJECTS for k in m.GROUPS["indian"]))


class ProductFlowerMatchTests(unittest.TestCase):
    def test_product_and_flower_names_resolve(self):
        from t2i.photopack import find_subject
        subs = ["laptop", "smartphone", "headphones", "sneakers", "wristwatch", "backpack", "sunglasses",
                "perfume bottle", "handbag", "water bottle", "desk lamp", "potted plant", "skincare cream",
                "leather boots", "gold ring", "rose", "sunflower", "tulip", "lotus", "daisy", "bottle", "mug"]
        cases = {"a new phone": "smartphone", "running shoes": "sneakers", "a watch on a table": "wristwatch",
                 "an iphone": "smartphone", "her purse": "handbag", "a reading lamp": "desk lamp",
                 "a perfume": "perfume bottle", "a steel water bottle": "water bottle",
                 "a glass bottle": "bottle", "red roses": "rose", "a field of sunflowers": "sunflower",
                 "yellow tulips": "tulip", "a houseplant": "potted plant", "winter boots": "leather boots",
                 "a diamond ring": "gold ring", "moisturizer": "skincare cream"}
        for text, want in cases.items():
            self.assertEqual(find_subject(text, subs), want, text)

    def test_generator_has_products_and_flowers(self):
        import sys
        sys.path.insert(0, "tools")
        import make_photo_pack as m
        self.assertEqual((len(m.GROUPS["products"]), len(m.GROUPS["flowers"])), (20, 10))
        self.assertTrue(all(k in m.SUBJECTS for g in ("products", "flowers") for k in m.GROUPS[g]))


if __name__ == "__main__":
    unittest.main()
