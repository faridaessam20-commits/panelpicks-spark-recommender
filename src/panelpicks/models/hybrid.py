"""Extra model - Hybrid: a weighted blend of three trained models.

    score(u,i) = w_cf * CF(u,i) + w_als * ALS_implicit(u,i) + w_content * Content(u,i)

* Item-based CF knows which works are read together (next volume of a series),
* implicit ALS summarises the reader's whole taste,
* content TF-IDF knows what a comic is about.

Their scores live on different scales, so each one is first rescaled to 0..1 per
reader over that model's best candidates. A work that a model did not put among
its candidates gets 0 from that model. The weights are chosen on the validation
slice of train (see tuning.py), never on the test set.

The hybrid ranks only: it blends preference scores, not stars, so it has no RMSE.
"""
from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

NAME = "Hybrid (CF + ALS + content)"
PARTS = ("item_cf", "als_implicit", "content")


@dataclass
class State:
    weights: dict


def rescale(scored: DataFrame, name: str) -> DataFrame:
    """user_idx, item_idx, score -> user_idx, item_idx, <name> in 0..1 per user."""
    w = Window.partitionBy("user_idx")
    return (
        scored.withColumn("lo", F.min("score").over(w)).withColumn("hi", F.max("score").over(w))
        .select("user_idx", "item_idx",
                F.when(F.col("hi") > F.col("lo"), (F.col("score") - F.col("lo")) / (F.col("hi") - F.col("lo")))
                .otherwise(F.lit(1.0)).alias(name))
    )


def candidates(scored: dict[str, DataFrame]) -> DataFrame:
    """Union of the candidates of the three models, one rescaled column per model."""
    out = None
    for name in PARTS:
        part = rescale(scored[name], name)
        out = part if out is None else out.join(part, ["user_idx", "item_idx"], "full")
    return out.fillna(0.0, list(PARTS))


def blend(cands: DataFrame, weights: dict) -> DataFrame:
    score = sum((F.lit(float(weights[p])) * F.col(p) for p in PARTS), F.lit(0.0))
    return cands.select("user_idx", "item_idx", score.alias("score"))
