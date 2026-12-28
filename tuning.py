"""Stage 5 - Choose hyper-parameters on a validation slice of TRAIN.

The newest 10% of each reader's train ratings become the validation slice; the
test set is never read here. Three searches run, each on the metric that matches
what the model is for:

    explicit ALS   rank x regParam                       -> lowest validation RMSE
    implicit ALS   training signal x alpha, then rank    -> highest validation NDCG@10
    hybrid         weights of CF / ALS implicit / content -> highest validation NDCG@10

The winners are written to results/tuning.json, which the train stage (and the
live demo) reads.
"""
from __future__ import annotations

import json
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from . import config as C
from .evaluation import ranking_quality
from .models import als, content, hybrid, item_cf
from .models.common import rank_and_fill
from .spark import read, save_json, timed, write
from .split import temporal_split


def best_params() -> dict:
    """Winners of the last tuning run, or the defaults in config.py."""
    best = {"als": dict(C.ALS_DEFAULT), "als_implicit": dict(C.ALS_IMPLICIT), "hybrid": dict(C.HYBRID_WEIGHTS)}
    if C.TUNING_FILE.exists():
        best.update(json.loads(C.TUNING_FILE.read_text(encoding="utf-8"))["best"])
    return best


def _weight_grid(step: float):
    """All (w_cf, w_als, w_content) with the given step that sum to 1."""
    n = round(1 / step)
    return [dict(zip(hybrid.PARTS, (a / n, b / n, (n - a - b) / n)))
            for a in range(n + 1) for b in range(n + 1 - a)]


def run(spark: SparkSession) -> dict:
    with timed("tune.validation_split"):
        fit, valid = temporal_split(read(spark, "gold/train"), C.VALIDATION_FRACTION)
        fit = write(fit, "gold/tune_fit").cache()
        valid = write(valid.join(fit.select("item_idx").distinct(), "item_idx", "left_semi"),
                      "gold/tune_valid").cache()
        users = write(
            valid.where(F.col("rating") >= C.RELEVANCE_THRESHOLD).select("user_idx").distinct()
            .orderBy(F.xxhash64("user_idx", F.lit(C.SEED + 1))).limit(C.N_TUNE_USERS).coalesce(1),
            "gold/tune_users").cache()
        sizes = {"fit": fit.count(), "validation": valid.count(), "users": users.count()}
        print("[PanelPicks] tuning data:", sizes)

    out = {"data": sizes, "als": [], "als_implicit": [], "hybrid": [], "best": {}}

    def ndcg(scored) -> float:
        recs, _ = rank_and_fill(spark, scored, users, fit, C.K)
        return ranking_quality(recs, valid, users)[f"NDCG@{C.K}"]

    with timed("tune.als_explicit"):
        ev = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
        for rank in C.ALS_GRID["rank"]:
            for reg in C.ALS_GRID["regParam"]:
                t0 = time.perf_counter()
                st = als.fit(spark, fit, {"rank": rank, "regParam": reg})
                rmse = ev.evaluate(als.predict_ratings(spark, st, valid)
                                   .join(valid.select("user_idx", "item_idx", "rating"), ["user_idx", "item_idx"]))
                out["als"].append({"rank": rank, "regParam": reg, "val_RMSE": rmse,
                                   "seconds": round(time.perf_counter() - t0, 1)})
                print("[PanelPicks]   explicit ALS", out["als"][-1], flush=True)
        win = min(out["als"], key=lambda r: r["val_RMSE"])
        out["best"]["als"] = {"rank": win["rank"], "regParam": win["regParam"]}

    with timed("tune.als_implicit"):
        best, best_scored = None, None

        def trial(params: dict):
            nonlocal best, best_scored
            t0 = time.perf_counter()
            scored = als.recommend(spark, als.fit_implicit(spark, fit, params), users, fit).cache()
            row = {**params, f"val_NDCG@{C.K}": ndcg(scored), "seconds": round(time.perf_counter() - t0, 1)}
            out["als_implicit"].append(row)
            print("[PanelPicks]   implicit ALS", row, flush=True)
            if best is None or row[f"val_NDCG@{C.K}"] > best[f"val_NDCG@{C.K}"]:
                if best_scored is not None:
                    best_scored.unpersist()
                best, best_scored = row, scored
            else:
                scored.unpersist()

        g = C.ALS_IMPLICIT_GRID
        for signal in g["signal"]:
            for alpha in g["alpha"]:
                trial({"signal": signal, "rank": g["rank"][0], "regParam": C.ALS_IMPLICIT["regParam"], "alpha": alpha})
        keep = {k: best[k] for k in ("signal", "regParam", "alpha")}
        for rank in g["rank"][1:]:          # larger ranks only for the best signal/alpha
            trial({**keep, "rank": rank})
        out["best"]["als_implicit"] = {k: best[k] for k in ("signal", "rank", "regParam", "alpha")}

    with timed("tune.hybrid"):
        # CF neighbours of this stage are learned from `fit`; the train stage overwrites them from `train`.
        scored = {
            "item_cf": item_cf.recommend(spark, item_cf.fit(spark, fit), users, fit),
            "als_implicit": best_scored,
            "content": content.recommend(spark, content.fit(spark, fit), users, fit),
        }
        cands = write(hybrid.candidates(scored), "gold/tune_hybrid_candidates").cache()
        order = Window.partitionBy("user_idx").orderBy(F.desc("score"), "item_idx")
        for weights in _weight_grid(C.HYBRID_STEP):
            top = (hybrid.blend(cands, weights).withColumn("rank", F.row_number().over(order))
                   .where(F.col("rank") <= C.K))
            out["hybrid"].append({**weights, f"val_NDCG@{C.K}": ranking_quality(top, valid, users)[f"NDCG@{C.K}"]})
        win = max(out["hybrid"], key=lambda r: r[f"val_NDCG@{C.K}"])
        out["best"]["hybrid"] = {p: win[p] for p in hybrid.PARTS}
        print("[PanelPicks]   hybrid", win, flush=True)
        cands.unpersist()

    best_scored.unpersist()
    for df in (fit, valid, users):
        df.unpersist()
    save_json(out, "tuning.json")
    print("[PanelPicks] best settings:", out["best"])
    return {"best": out["best"]}
