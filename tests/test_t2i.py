import json
import random
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
