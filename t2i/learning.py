"""Self-learning loop.

Every (dimension, value) pair keeps a Beta posterior of "users liked this".
Generation uses Thompson sampling: values that were liked get chosen more,
but unproven values still get tried, so the engine keeps exploring.

Learning is context aware: statistics are kept globally and per domain
(a good palette for a bakery photo is not necessarily good for a UI mockup).

What is stored is only counts. No prompts, no images, no personal data.
That is what makes the optional community sharing safe.
"""
from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

VERSION = 1
COUNT_CAP = 200.0        # halve counts beyond this so old taste can be overtaken
CONTEXT_WEIGHT = 1.0     # per-domain evidence
LOCAL_GLOBAL_WEIGHT = 0.4   # your own cross-domain evidence
COMMUNITY_WEIGHT = 0.3   # shipped community evidence (weaker than your own)
MERGE_CAP = 50.0         # one merged file can add at most this much per cell


def home_dir() -> Path:
    return Path(os.environ.get("T2I_HOME") or Path.home() / ".t2i")


def _empty() -> dict:
    return {"version": VERSION, "feedback_events": 0, "global": {}, "ctx": {}}


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("version") == VERSION:
            data.setdefault("global", {})
            data.setdefault("ctx", {})
            data.setdefault("feedback_events", 0)
            return data
    except (OSError, ValueError):
        pass
    return _empty()


def _cell(table: dict, dim: str, value: str) -> list:
    return table.setdefault(dim, {}).setdefault(value, [0.0, 0.0])


def _peek(table: dict, dim: str, value: str) -> tuple:
    c = table.get(dim, {}).get(value)
    return (c[0], c[1]) if c else (0.0, 0.0)


class Learner:
    """Local learner plus a read-only community prior."""

    def __init__(self, home: Path | None = None, community_path: Path | None = None):
        self.home = Path(home) if home else home_dir()
        self.path = self.home / "learned.json"
        self.state = _load(self.path)
        community_path = community_path or Path(__file__).parent / "data" / "community_prior.json"
        self.community = _load(Path(community_path))

    # ---- reading -----------------------------------------------------------
    def evidence(self, dim: str, value: str, domain: str | None) -> tuple:
        pos = neg = 0.0
        if domain:
            p, n = _peek(self.state["ctx"].get(domain, {}), dim, value)
            pos, neg = pos + CONTEXT_WEIGHT * p, neg + CONTEXT_WEIGHT * n
            p, n = _peek(self.community["ctx"].get(domain, {}), dim, value)
            pos, neg = pos + COMMUNITY_WEIGHT * p, neg + COMMUNITY_WEIGHT * n
        p, n = _peek(self.state["global"], dim, value)
        pos, neg = pos + LOCAL_GLOBAL_WEIGHT * p, neg + LOCAL_GLOBAL_WEIGHT * n
        p, n = _peek(self.community["global"], dim, value)
        pos, neg = pos + COMMUNITY_WEIGHT * 0.5 * p, neg + COMMUNITY_WEIGHT * 0.5 * n
        return pos, neg

    def choose(self, dim: str, options: list, domain: str | None, rng: random.Random) -> str:
        best, best_draw = options[0], -1.0
        for opt in options:
            pos, neg = self.evidence(dim, opt, domain)
            draw = rng.betavariate(1.0 + pos, 1.0 + neg)
            if draw > best_draw:
                best, best_draw = opt, draw
        return best

    def mean(self, dim: str, value: str, domain: str | None = None) -> float:
        pos, neg = self.evidence(dim, value, domain)
        return (1.0 + pos) / (2.0 + pos + neg)

    # ---- writing -------------------------------------------------------------
    def reward(self, values: dict, reward: float, weight: float = 1.0, skip=()) -> None:
        """Record one piece of feedback. reward in [0, 1]."""
        reward = min(1.0, max(0.0, reward))
        domain = values.get("domain_and_use_case")
        tables = [self.state["global"]]
        if domain:
            tables.append(self.state["ctx"].setdefault(domain, {}))
        for dim, value in values.items():
            if dim in skip or dim in ("negative_constraints",) or not isinstance(value, str):
                continue
            for t in tables:
                cell = _cell(t, dim, value)
                cell[0] += weight * reward
                cell[1] += weight * (1.0 - reward)
                if cell[0] + cell[1] > COUNT_CAP:
                    cell[0] /= 2.0
                    cell[1] /= 2.0
        self.state["feedback_events"] += 1

    def save(self) -> None:
        _atomic_write(self.path, self.state)

    # ---- sharing (counts only) -----------------------------------------------
    def export_counts(self) -> dict:
        """Anonymous, prompt-free statistics you can share."""
        def r(t):
            return {d: {v: [round(c[0], 3), round(c[1], 3)] for v, c in vals.items()}
                    for d, vals in t.items()}
        return {
            "version": VERSION,
            "feedback_events": self.state["feedback_events"],
            "global": r(self.state["global"]),
            "ctx": {dom: r(t) for dom, t in self.state["ctx"].items()},
        }

    def merge_counts(self, other: dict, into_community: bool = False) -> int:
        """Add someone else's exported counts (capped, so no one can dominate)."""
        if not isinstance(other, dict) or other.get("version") != VERSION:
            raise ValueError("not a t2i counts file")
        target = self.community if into_community else self.state
        added = 0

        def add(dst, src):
            nonlocal added
            for dim, vals in src.items():
                if not isinstance(vals, dict):
                    continue
                for value, c in vals.items():
                    if not (isinstance(c, list) and len(c) == 2):
                        continue
                    try:
                        p = min(MERGE_CAP, max(0.0, float(c[0])))
                        n = min(MERGE_CAP, max(0.0, float(c[1])))
                    except (TypeError, ValueError):
                        continue
                    cell = _cell(dst, dim, str(value))
                    cell[0] += p
                    cell[1] += n
                    added += 1

        add(target["global"], other.get("global", {}))
        for dom, t in other.get("ctx", {}).items():
            if isinstance(t, dict):
                add(target["ctx"].setdefault(str(dom), {}), t)
        target["feedback_events"] += int(other.get("feedback_events", 0) or 0)
        return added

    # ---- reporting -----------------------------------------------------------
    def top(self, dim: str, domain: str | None = None, n: int = 5) -> list:
        table = self.state["ctx"].get(domain, {}) if domain else self.state["global"]
        rows = []
        for value, (p, q) in table.get(dim, {}).items():
            rows.append((value, (1 + p) / (2 + p + q), p + q))
        rows.sort(key=lambda r: (-r[1], -r[2]))
        return rows[:n]
