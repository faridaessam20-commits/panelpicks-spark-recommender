"""Stage 4 - ONE shared train/test split (silver -> gold).

Per-user *temporal* 80/20 split: for every user the oldest 80% of their ratings
go to train and the newest 20% go to test.  This mimics reality (we predict what
a reader will rate next from what they rated before) and avoids leaking future
taste into training - a random split would let a model "see the future".

The split is written once to Parquet and every model reads exactly these files,
so all four models are compared on identical data.  Test rows whose work never
appears in train are dropped (no model - not even ALS - can score them), and a
fixed, seeded sample of evaluation users is stored for the ranking metrics.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from . import config as C
from .spark import read, timed, write


def temporal_split(ratings: DataFrame, test_fraction: float, key: str = "user_idx"):
    w = Window.partitionBy(key).orderBy("ts", "item_idx")
    ranked = (
        ratings.withColumn("pos", F.row_number().over(w))
        .withColumn("n", F.count("*").over(Window.partitionBy(key)))
        # number of train rows: at least 1, at most n-1
        .withColumn("n_train", F.greatest(F.lit(1), F.least(F.col("n") - 1,
                                                          F.ceil(F.col("n") * (1 - test_fraction)))))
    )
    train = ranked.where(F.col("pos") <= F.col("n_train")).drop("pos", "n", "n_train")
    test = ranked.where(F.col("pos") > F.col("n_train")).drop("pos", "n", "n_train")
    return train, test


def run(spark: SparkSession) -> dict:
    with timed("split.temporal"):
        ratings = read(spark, "silver/ratings")
        train, test = temporal_split(ratings, C.TEST_FRACTION)
        train = write(train, "gold/train")
        test = test.join(train.select("item_idx").distinct(), "item_idx", "left_semi")
        test = write(test, "gold/test")

    with timed("split.eval_users"):
        relevant_users = (
            test.where(F.col("rating") >= C.RELEVANCE_THRESHOLD)
            .select("user_idx").distinct()
        )
        eval_users = (
            relevant_users.withColumn("h", F.xxhash64("user_idx", F.lit(C.SEED)))
            .orderBy("h").limit(C.N_EVAL_USERS).drop("h")
        )
        eval_users = write(eval_users.coalesce(1), "gold/eval_users")

    stats = {
        "train": train.count(),
        "test": test.count(),
        "eval_users": eval_users.count(),
        "users_with_relevant_test": relevant_users.count(),
    }
    print("[PanelPicks] gold:", stats)
    return stats
