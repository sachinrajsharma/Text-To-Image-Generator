"""Shows the learning loop working: a pretend user who likes warm palettes and
flat/geometric styles rates candidates, and we watch the hit rate climb.

    python examples/simulate_learning.py
"""
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from t2i.engine import PromptEngine
from t2i.learning import Learner


def user_score(v: dict) -> float:
    """Hidden taste of the simulated user, 0..1 (noisy)."""
    s = 0.15
    if any(k in v["color_palette"] for k in ("terracotta", "sunset", "mustard", "coral")):
        s += 0.4
    if any(k in v["visual_style_and_medium"] for k in ("flat", "bauhaus", "geometric")):
        s += 0.3
    if "negative_space" in v["composition_and_framing"]:
        s += 0.15
    return min(1.0, s)


def main(rounds=300, per_round=4):
    e = PromptEngine()
    with tempfile.TemporaryDirectory() as d:
        L = Learner(Path(d))
        rng = random.Random(0)
        window, log = [], []
        for r in range(rounds):
            cands = [e.sample(rng, L, None).values for _ in range(per_round)]
            scores = [user_score(c) + rng.gauss(0, 0.05) for c in cands]
            best = scores.index(max(scores))
            for i, c in enumerate(cands):
                L.reward(c, 1.0 if i == best else 0.3)
            window.append(sum(user_score(c) for c in cands) / per_round)
            if (r + 1) % 50 == 0:
                log.append((r + 1, sum(window) / len(window)))
                window = []
        print("round   avg quality of generated candidates (higher is better)")
        for r, q in log:
            print(f"{r:5d}   {q:.3f}")


if __name__ == "__main__":
    main()
