"""Model 1 - Popularity baseline (the reference point).

* Ranking: everyone gets the same list - the works with the most "loved"
  ratings (>= 4 stars) in train, minus what they already rated.
* Rating prediction: the work's *damped* (Bayesian) mean rating
      (sum_ratings + m * global_mean) / (n_ratings + m)
  so a work with two 5-star ratings is not ranked above a classic with
  thousands of 4.6-star ratings.
"""
from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from .. import config as C
from .common import popularity_ranking

NAME = "Popularity"


@dataclass
class State:
    item_stats: DataFrame
    ranking: DataFrame
    global_mean: float


def fit(spark: SparkSession, train: DataFrame) -> State:
    mu = train.agg(F.avg("rating")).first()[0]
    m = C.POP_DAMPING
    item_stats = train.groupBy("item_idx").agg(
        ((F.sum("rating") + F.lit(m * mu)) / (F.count("*") + F.lit(m))).alias("damped_mean")
    ).cache()
    ranking = popularity_ranking(train).cache()
    return State(item_stats, ranking, float(mu))


def predict_ratings(spark: SparkSession, st: State, test: DataFrame) -> DataFrame:
    return (
        test.join(st.item_stats, "item_idx", "left")
        .select("user_idx", "item_idx",
                F.coalesce("damped_mean", F.lit(st.global_mean)).alias("prediction"))
    )


def recommend(spark: SparkSession, st: State, eval_users: DataFrame, train: DataFrame) -> DataFrame:
    top = st.ranking.where(F.col("pop_rank") <= C.SCORING_CANDIDATES)
    return eval_users.crossJoin(F.broadcast(top)).select(
        "user_idx", "item_idx", F.col("pop_score").cast("double").alias("score"))
