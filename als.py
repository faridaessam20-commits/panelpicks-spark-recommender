"""Model 3 - ALS matrix factorisation (Spark MLlib).

Every user u and work i get a latent vector (rank r); a rating is approximated
by their dot product.  ALS alternates: fix the item vectors and solve a small
least-squares problem for every user (in parallel), then fix the users and solve
for every item.  regParam (L2) prevents over-fitting the sparse matrix.

Hyper-parameters are chosen in tuning.py on a *validation* slice (the newest 10%
of each user's TRAIN ratings) - the test set is never touched while tuning.

Top-K: the user vectors of the evaluation users are scored against the full
item-factor matrix in blocks (the same blocked dot-product idea MLlib uses in
recommendForAllUsers), with already-read works masked out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .. import config as C
from .common import REC_SCHEMA, clip_rating

NAME = "ALS (MF)"
NAME_IMPLICIT = "ALS implicit (MF, ranking)"


@dataclass
class State:
    model: ALSModel
    params: dict


def _als(rank: int, reg: float) -> ALS:
    return ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=rank,
               regParam=reg, maxIter=C.ALS_MAX_ITER, coldStartStrategy="drop",
               nonnegative=False, implicitPrefs=False, seed=C.SEED)


def fit(spark: SparkSession, train: DataFrame, params: dict | None = None) -> State:
    p = params or C.ALS_DEFAULT
    return State(_als(p["rank"], p["regParam"]).fit(train), dict(p))


def implicit_signal(train: DataFrame, signal: str) -> DataFrame:
    """Strength of each observed interaction.

    "all"   - every rating counts, weighted by its stars (1..5)
    "liked" - only ratings >= 4 count, weighted 1 (4 stars) or 2 (5 stars)
    """
    if signal == "all":
        return train.withColumn("strength", F.col("rating").cast("float"))
    floor = C.RELEVANCE_THRESHOLD - 1
    return (train.where(F.col("rating") > floor)
            .withColumn("strength", (F.col("rating") - F.lit(floor)).cast("float")))


def fit_implicit(spark: SparkSession, train: DataFrame, params: dict | None = None) -> State:
    """Implicit-feedback ALS (Hu, Koren & Volinsky 2008) - same MLlib ALS class.

    Explicit ALS only learns from the ratings that exist, so it never learns which
    works a reader would NOT pick up; its top-K is dominated by obscure works with a
    few 5-star ratings.  The implicit variant treats each interaction as
    "preference = 1" with confidence 1 + alpha * strength and every other work as a
    weak 0 - exactly the "will they read it?" question the ranking metrics ask.
    It produces preference scores, not stars, so it has no RMSE/MAE.
    """
    p = params or C.ALS_IMPLICIT
    model = ALS(userCol="user_idx", itemCol="item_idx", ratingCol="strength", rank=p["rank"],
                regParam=p["regParam"], alpha=p["alpha"], maxIter=C.ALS_MAX_ITER,
                implicitPrefs=True, coldStartStrategy="drop", seed=C.SEED).fit(implicit_signal(train, p["signal"]))
    return State(model, dict(p))


def predict_ratings(spark: SparkSession, st: State, test: DataFrame) -> DataFrame:
    return st.model.transform(test.select("user_idx", "item_idx")).select(
        "user_idx", "item_idx", clip_rating(F.col("prediction")).alias("prediction"))


def blocked_topk(spark: SparkSession, user_rows: DataFrame, item_ids: np.ndarray,
                 item_mat: np.ndarray, n: int) -> DataFrame:
    """user_rows: user_idx, vec (array<float>), seen (array<int>).

    item_mat (items x rank) is broadcast once; every partition scores its users
    in a single matrix product and keeps the n best unseen items.
    """
    sc = spark.sparkContext
    b_ids = sc.broadcast(item_ids)
    b_mat = sc.broadcast(item_mat.astype(np.float32))

    def score_partition(rows):
        ids, mat = b_ids.value, b_mat.value
        pos = {int(x): p for p, x in enumerate(ids)}
        rows = list(rows)
        for s in range(0, len(rows), 256):
            block = rows[s:s + 256]
            U = np.asarray([r["vec"] for r in block], dtype=np.float32)
            S = U @ mat.T
            for row_i, r in enumerate(block):
                sc_row = S[row_i]
                seen = [pos[x] for x in (r["seen"] or []) if x in pos]
                if seen:
                    sc_row[seen] = -np.inf
                top = np.argpartition(-sc_row, min(n, len(sc_row) - 1))[:n]
                for t in top:
                    if np.isfinite(sc_row[t]):
                        yield (int(r["user_idx"]), int(ids[t]), float(sc_row[t]))

    return spark.createDataFrame(user_rows.rdd.mapPartitions(score_partition), REC_SCHEMA)


def recommend(spark: SparkSession, st: State, eval_users: DataFrame, train: DataFrame) -> DataFrame:
    items = st.model.itemFactors.orderBy("id").collect()
    item_ids = np.array([r["id"] for r in items], dtype=np.int64)
    item_mat = np.array([r["features"] for r in items], dtype=np.float32)
    seen = train.join(eval_users, "user_idx", "left_semi").groupBy("user_idx").agg(
        F.collect_list("item_idx").alias("seen"))
    user_rows = (
        st.model.userFactors.select(F.col("id").alias("user_idx"), F.col("features").alias("vec"))
        .join(eval_users, "user_idx", "left_semi")
        .join(seen, "user_idx", "left")
        .repartition(C.SHUFFLE_PARTITIONS)
    )
    return blocked_topk(spark, user_rows, item_ids, item_mat, C.SCORING_CANDIDATES)
