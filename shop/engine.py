"""Live recommendations for a NEW reader, from the models trained by the Spark pipeline.

The visitor picks a few comics and gives them stars. Each advisor answers with
the model it represents (all model artefacts were produced by `run_pipeline.py`):

    Poppy  popularity       most-rated works
    Nell   item-based CF    sum of CF similarities to the picks (weight = stars - 2.5)
    Tess   content TF-IDF   sum of content similarities to the picks
    Max    implicit ALS     "fold-in": solve the ALS least-squares problem for a
                            brand-new user vector, then score every work
    Inky   hybrid           weighted blend of Nell's, Max's and Tess's scores
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(os.environ.get("PP_RESULTS_DIR", Path(__file__).resolve().parents[1] / "results"))
GENERIC = re.compile(r"c.mic|graphic|^mang|^gn$|fiction|to-read|book|^read|owned|favou?rite|library|^novel", re.I)
SERIES = re.compile(r"\(([^()#]+?),?\s*#[\d.]+\)\s*$")


def series_of(title: str) -> str | None:
    m = SERIES.search(str(title))
    return m.group(1).strip().lower() if m else None


@dataclass
class Rec:
    item_idx: int
    score: float
    because: int | None = None   # the pick that contributed most
    next_in_series: bool = False


class Engine:
    def __init__(self, res: Path = RES):
        self.items = pd.read_parquet(res / "dashboard" / "items.parquet").set_index("item_idx")
        tags = pd.read_parquet(res / "app" / "item_tags.parquet").set_index("item_idx")
        self.items = self.items.join(tags, how="left")
        self.items["series"] = self.items["title"].map(series_of)
        self.popular = self.items.sort_values("n_ratings", ascending=False).index.to_numpy()
        self.nbrs = {"item_cf": self._load_nbrs(res / "app" / "cf_neighbours.parquet"),
                     "content": self._load_nbrs(res / "app" / "content_neighbours.parquet")}
        f = np.load(res / "app" / "als_factors.npz")
        self.als_ids, self.Y = f["item_ids"], f["factors"].astype(np.float64)
        self.als_pos = {int(i): p for p, i in enumerate(self.als_ids)}
        self.als_reg, self.als_alpha = float(f["reg"]), float(f["alpha"])
        self.als_signal = str(f["signal"])
        self.YtY = self.Y.T @ self.Y
        self.weights = json.loads((res / "app" / "hybrid_weights.json").read_text(encoding="utf-8"))

    @staticmethod
    def _load_nbrs(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        df = pd.read_parquet(path, columns=["item_idx", "nbr_idx", "sim"]).sort_values(["item_idx", "sim"],
                                                                                      ascending=[True, False])
        keys, starts = np.unique(df["item_idx"].to_numpy(), return_index=True)
        nb, sim = df["nbr_idx"].to_numpy(), df["sim"].to_numpy()
        bounds = list(starts[1:]) + [len(df)]
        return {int(k): (nb[s:e], sim[s:e]) for k, s, e in zip(keys, starts, bounds)}

    # ------------------------------------------------------------------ advisors
    def recommend(self, advisor: str, picks: dict[int, float], k: int = 10) -> list[Rec]:
        if advisor == "popularity":
            recs = [Rec(int(i), float(self.items.at[i, "n_ratings"])) for i in self.popular[: k + len(picks)]
                    if i not in picks]
        elif advisor in ("item_cf", "content"):
            recs = self._neighbour_recs(self.nbrs[advisor], picks)
        elif advisor == "als":
            recs = self._als_recs(picks)
        elif advisor == "hybrid":
            recs = self._hybrid_recs(picks)
        else:
            raise ValueError(advisor)
        recs = [r for r in recs if r.item_idx not in picks and r.item_idx in self.items.index][:k]
        pick_series = {self.items.at[p, "series"] for p in picks if p in self.items.index}
        pick_series = {s for s in pick_series if isinstance(s, str)}
        for r in recs:
            s = self.items.at[r.item_idx, "series"]
            r.next_in_series = isinstance(s, str) and s in pick_series
        return recs

    def _neighbour_recs(self, table, picks) -> list[Rec]:
        score: dict[int, float] = {}
        best: dict[int, tuple[float, int]] = {}
        for p, stars in picks.items():
            if p not in table:
                continue
            w = stars - 2.5
            for n, s in zip(*table[p]):
                n = int(n)
                score[n] = score.get(n, 0.0) + s * w
                if s * w > best.get(n, (-1e9, 0))[0]:
                    best[n] = (s * w, p)
        ranked = sorted((n for n in score if score[n] > 0), key=lambda n: -score[n])
        return [Rec(n, score[n], best[n][1]) for n in ranked]

    def _hybrid_recs(self, picks, depth: int = 300) -> list[Rec]:
        """Same blend as models/hybrid.py: rescale each model's scores to 0..1, then mix them."""
        score: dict[int, float] = {}
        because: dict[int, tuple[float, int | None]] = {}
        for name, recs in (("item_cf", self._neighbour_recs(self.nbrs["item_cf"], picks)),
                           ("als_implicit", self._als_recs(picks, depth)),
                           ("content", self._neighbour_recs(self.nbrs["content"], picks))):
            recs = [r for r in recs if r.item_idx not in picks][:depth]
            if not recs:
                continue
            hi, lo = recs[0].score, recs[-1].score
            for r in recs:
                part = self.weights[name] * ((r.score - lo) / (hi - lo) if hi > lo else 1.0)
                score[r.item_idx] = score.get(r.item_idx, 0.0) + part
                if part > because.get(r.item_idx, (-1.0, None))[0]:
                    because[r.item_idx] = (part, r.because)
        return [Rec(i, s, because[i][1]) for i, s in sorted(score.items(), key=lambda kv: -kv[1])]

    def _als_recs(self, picks, n: int = 60) -> list[Rec]:
        # the same signal as models/als.py: every rating, or only the liked ones (>= 4 stars)
        floor = 0 if self.als_signal == "all" else 3
        rows = [(self.als_pos[p], r - floor) for p, r in picks.items() if p in self.als_pos and r > floor]
        if not rows:
            return []
        rated = [p for p, r in picks.items() if p in self.als_pos and r > floor]
        idx = np.array([i for i, _ in rows])
        conf = 1.0 + self.als_alpha * np.array([r for _, r in rows], dtype=np.float64)
        Yu = self.Y[idx]
        A = self.YtY + (Yu.T * (conf - 1.0)) @ Yu + self.als_reg * len(rows) * np.eye(self.Y.shape[1])
        x = np.linalg.solve(A, Yu.T @ conf)          # the new reader's hidden taste vector
        scores = self.Y @ x
        top = np.argsort(-scores)[:n]
        # "because": the pick whose factors are closest to the recommended work
        return [Rec(int(self.als_ids[t]), float(scores[t]),
                    int(rated[int(np.argmax(Yu @ self.Y[t]))])) for t in top]

    # ------------------------------------------------------------------ helpers
    def shelf_dna(self, picks: dict[int, float], n: int = 10) -> list[str]:
        counts: dict[str, float] = {}
        for p, stars in picks.items():
            tags = self.items.at[p, "tags"] if p in self.items.index else None
            if tags is None or (isinstance(tags, float)):
                continue
            for rank, t in enumerate(t for t in list(tags) if not GENERIC.search(t)):
                counts[t] = counts.get(t, 0) + (stars - 2.5) * (1.0 / (1 + rank))
        return [t for t, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v > 0][:n]

    def find(self, title_part: str) -> int | None:
        hit = self.items[self.items["title"].str.contains(title_part, case=False, regex=False, na=False)]
        return int(hit["n_ratings"].idxmax()) if len(hit) else None
