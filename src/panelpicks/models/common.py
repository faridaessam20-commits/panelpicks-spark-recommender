"""Helpers shared by the four models."""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from .. import config as C

REC_SCHEMA = T.StructType([
    T.StructField("user_idx", T.IntegerType()),
    T.StructField("item_idx", T.IntegerType()),
    T.StructField("score", T.DoubleType()),
])

PRED_SCHEMA = T.StructType([
    T.StructField("user_idx", T.IntegerType()),
    T.StructField("item_idx", T.IntegerType()),
    T.StructField("prediction", T.DoubleType()),
])


def preference_weight(rating_col: str = "rating") -> F.Column:
    """How much a past rating says 'I liked this' (used by CF and content ranking).

    1-2 stars push away (negative), 3 is a mild yes, 5 is a strong yes.
    """
    return F.col(rating_col) - F.lit(2.5)


def clip_rating(col: F.Column) -> F.Column:
    return F.least(F.lit(5.0), F.greatest(F.lit(1.0), col))


def popularity_ranking(train: DataFrame) -> DataFrame:
    """item_idx, pop_score, pop_rank - 'most loved' = number of ratings >= 4."""
    stats = train.groupBy("item_idx").agg(
        F.sum((F.col("rating") >= C.RELEVANCE_THRESHOLD).cast("int")).alias("loved"),
        F.count("*").alias("n"),
    )
    return (
        stats.withColumn("pop_score", F.col("loved") + F.col("n") / F.lit(1e6))
        .withColumn("pop_rank", F.row_number().over(Window.orderBy(F.desc("pop_score"), "item_idx")))
        .select("item_idx", "pop_score", "pop_rank")
    )


def rank_and_fill(spark: SparkSession, scored: DataFrame, eval_users: DataFrame,
                  train: DataFrame, k: int = C.K) -> tuple[DataFrame, float]:
    """Turn (user_idx, item_idx, score) into a top-k list per evaluation user.

    Items already rated in train are removed. Users for whom the model produced
    fewer than k items (e.g. no liked history for CF) are topped up with the most
    popular unseen works, and the share of filled slots is reported - it is the
    same rule for every model, so the comparison stays fair.
    """
    seen = train.join(eval_users, "user_idx", "left_semi").select("user_idx", "item_idx")
    scored = scored.join(eval_users, "user_idx", "left_semi").join(seen, ["user_idx", "item_idx"], "left_anti")
    w = Window.partitionBy("user_idx").orderBy(F.desc("score"), "item_idx")
    model_top = scored.withColumn("rank", F.row_number().over(w)).where(F.col("rank") <= k)

    have = model_top.groupBy("user_idx").agg(F.count("*").alias("n_have"))
    need = eval_users.join(have, "user_idx", "left").fillna(0, subset=["n_have"]).where(F.col("n_have") < k)
    top_pop = popularity_ranking(train).where(F.col("pop_rank") <= C.SCORING_CANDIDATES)
    filler = (
        need.crossJoin(F.broadcast(top_pop))
        .join(seen, ["user_idx", "item_idx"], "left_anti")
        .join(model_top.select("user_idx", "item_idx"), ["user_idx", "item_idx"], "left_anti")
        .withColumn("r", F.row_number().over(Window.partitionBy("user_idx").orderBy("pop_rank")))
        .withColumn("rank", F.col("n_have") + F.col("r"))
        .where(F.col("rank") <= k)
        .select("user_idx", "item_idx", F.lit(None).cast("double").alias("score"), "rank")
    )
    recs = model_top.select("user_idx", "item_idx", "score", "rank").unionByName(filler)
    recs = recs.withColumn("filled", F.col("score").isNull()).localCheckpoint()
    filled_share = recs.agg(F.avg(F.col("filled").cast("double"))).first()[0] or 0.0
    return recs, float(filled_share)


def user_histories(train: DataFrame, users: DataFrame | None = None) -> DataFrame:
    """user_idx, items[], ratings[], mean_rating  (optionally only for `users`)."""
    t = train if users is None else train.join(users, "user_idx", "left_semi")
    return t.groupBy("user_idx").agg(
        F.collect_list(F.struct("item_idx", "rating")).alias("h"),
        F.avg("rating").alias("mean_rating"),
    ).select("user_idx", F.col("h.item_idx").alias("items"), F.col("h.rating").alias("ratings"),
             "mean_rating")
