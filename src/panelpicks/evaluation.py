"""Shared evaluation: the SAME metrics, computed the SAME way, for every model.

Rating prediction  : RMSE, MAE on every (user, work) pair of the test set.
Top-K ranking      : Precision@K, Recall@K, NDCG@K on the fixed evaluation users.
                     A test work is *relevant* when the user rated it >= 4.
Beyond accuracy    : catalogue coverage@K and novelty@K (mean self-information
                     -log2(popularity) of the recommended works) - these explain
                     WHY a model wins or loses, e.g. popularity = low novelty.
"""
from __future__ import annotations

from pyspark.ml.evaluation import RankingEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from . import config as C


def rating_metrics(pred: DataFrame) -> dict:
    """pred: user_idx, item_idx, rating, prediction (all test rows)."""
    row = pred.select(
        F.sqrt(F.avg(F.pow(F.col("rating") - F.col("prediction"), 2))).alias("rmse"),
        F.avg(F.abs(F.col("rating") - F.col("prediction"))).alias("mae"),
        F.count("*").alias("n_predictions"),
    ).first()
    return {"RMSE": float(row["rmse"]), "MAE": float(row["mae"]), "n_predictions": int(row["n_predictions"])}


def ranking_quality(recs: DataFrame, test: DataFrame, eval_users: DataFrame, k: int = C.K) -> dict:
    """recs: user_idx, item_idx, rank (1 = best). Only ranks <= k are used."""
    recs = recs.where(F.col("rank") <= k).join(eval_users, "user_idx", "left_semi")
    relevant = (
        test.where(F.col("rating") >= C.RELEVANCE_THRESHOLD)
        .join(eval_users, "user_idx", "left_semi")
        .select("user_idx", "item_idx")
    )
    n_rel = relevant.groupBy("user_idx").agg(F.count("*").alias("n_rel"))
    hits = (
        recs.join(relevant, ["user_idx", "item_idx"])
        .groupBy("user_idx")
        .agg(F.count("*").alias("hits"),
             F.sum(1.0 / F.log2(F.col("rank") + 1.0)).alias("dcg"))
    )
    per_user = (
        eval_users.join(n_rel, "user_idx")
        .join(hits, "user_idx", "left")
        .fillna(0, subset=["hits", "dcg"])
        .withColumn("idcg", F.expr(
            f"aggregate(sequence(1, least(n_rel, {k})), 0D, (acc, r) -> acc + 1D / log2(r + 1D))"))
        .select(
            (F.col("hits") / F.lit(k)).alias("precision"),
            (F.col("hits") / F.col("n_rel")).alias("recall"),
            (F.col("dcg") / F.col("idcg")).alias("ndcg"),
            (F.col("hits") > 0).cast("double").alias("hit"),
        )
    )
    m = per_user.agg(F.avg("precision").alias("p"), F.avg("recall").alias("r"),
                     F.avg("ndcg").alias("n"), F.avg("hit").alias("h"),
                     F.count("*").alias("users")).first()
    return {
        f"Precision@{k}": float(m["p"]),
        f"Recall@{k}": float(m["r"]),
        f"NDCG@{k}": float(m["n"]),
        f"HitRate@{k}": float(m["h"]),
        "eval_users": int(m["users"]),
    }


def ranking_metrics(recs: DataFrame, test: DataFrame, eval_users: DataFrame,
                    train: DataFrame, n_catalog: int, k: int = C.K) -> dict:
    """ranking_quality plus catalogue coverage and novelty."""
    recs = recs.where(F.col("rank") <= k).join(eval_users, "user_idx", "left_semi")
    n_users_total = train.select("user_idx").distinct().count()
    popularity = train.groupBy("item_idx").agg((F.count("*") / F.lit(n_users_total)).alias("pop"))
    beyond = recs.join(popularity, "item_idx", "left").agg(
        F.countDistinct("item_idx").alias("distinct_items"),
        F.avg(-F.log2(F.coalesce("pop", F.lit(1.0 / n_users_total)))).alias("novelty"),
    ).first()
    return {
        **ranking_quality(recs, test, eval_users, k),
        f"Coverage@{k}": float(beyond["distinct_items"]) / n_catalog,
        f"Novelty@{k}": float(beyond["novelty"] or 0.0),
    }


def check_against_mllib(recs: DataFrame, test: DataFrame, eval_users: DataFrame, k: int = C.K) -> dict:
    """The same three metrics from Spark MLlib's RankingEvaluator, to verify our own code."""
    labels = (
        test.where(F.col("rating") >= C.RELEVANCE_THRESHOLD).join(eval_users, "user_idx", "left_semi")
        .groupBy("user_idx").agg(F.collect_list(F.col("item_idx").cast("double")).alias("label"))
    )
    lists = recs.where(F.col("rank") <= k).groupBy("user_idx").agg(
        F.expr("transform(array_sort(collect_list(struct(rank, item_idx))), x -> CAST(x.item_idx AS DOUBLE))")
        .alias("prediction"))
    both = labels.join(lists, "user_idx").cache()
    out = {name: float(RankingEvaluator(metricName=metric, k=k).evaluate(both))
           for name, metric in ((f"Precision@{k}", "precisionAtK"), (f"Recall@{k}", "recallAtK"),
                                (f"NDCG@{k}", "ndcgAtK"))}
    both.unpersist()
    return out
