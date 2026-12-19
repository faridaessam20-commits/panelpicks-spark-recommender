"""Model 2 - Item-based collaborative filtering (k-nearest-neighbour).

Similarity = *adjusted cosine* between two works, computed only from users who
rated both (ratings centred on each user's mean so a harsh and a generous rater
mean the same thing), multiplied by a significance weight n / (n + 25) so that
two works sharing 3 readers cannot look "identical".

All of it is plain Spark DataFrame work: a self-join of the rating table on
user_idx produces co-rated pairs, a groupBy sums them, a window keeps each
work's 50 best neighbours.  To keep the self-join from exploding (a reader with
2,000 ratings creates 2 million pairs) only each user's newest
CF_MAX_HISTORY ratings feed the similarity computation.

Prediction : r(u,i) = mean_u + sum_j sim(i,j) * (r_uj - mean_u) / sum_j |sim(i,j)|
             over the neighbours j of i that u rated (fallback: mean_u + item bias).
Ranking    : score(u,i) = sum_j sim(j,i) * (r_uj - 2.5) over u's history j.
"""
from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from .. import config as C
from ..spark import write
from .common import clip_rating, preference_weight

NAME = "Item-based CF"


@dataclass
class State:
    neighbours: DataFrame     # item_idx, nbr_idx, sim
    user_mean: DataFrame      # user_idx, mean_u
    item_bias: DataFrame      # item_idx, b_i
    global_mean: float
    n_pairs: int


def fit(spark: SparkSession, train: DataFrame) -> State:
    mu = float(train.agg(F.avg("rating")).first()[0])
    user_mean = train.groupBy("user_idx").agg(F.avg("rating").alias("mean_u")).cache()
    centred = train.join(user_mean, "user_idx").withColumn("dev", F.col("rating") - F.col("mean_u"))
    item_bias = (
        centred.groupBy("item_idx")
        .agg((F.sum("dev") / (F.count("*") + F.lit(C.POP_DAMPING))).alias("b_i"))
        .cache()
    )

    w = Window.partitionBy("user_idx").orderBy(F.desc("ts"))
    hist = (
        centred.withColumn("rn", F.row_number().over(w))
        .where((F.col("rn") <= C.CF_MAX_HISTORY) & (F.col("dev") != 0))
        .select("user_idx", "item_idx", "dev")
        .repartition(C.SHUFFLE_PARTITIONS, "user_idx")
        .cache()
    )
    norms = hist.groupBy("item_idx").agg(F.sqrt(F.sum(F.col("dev") ** 2)).alias("norm"))

    a = hist.select("user_idx", F.col("item_idx").alias("i"), F.col("dev").alias("di"))
    b = hist.select("user_idx", F.col("item_idx").alias("j"), F.col("dev").alias("dj"))
    pairs = (
        a.join(b, "user_idx").where(F.col("i") < F.col("j"))
        .groupBy("i", "j")
        .agg(F.sum(F.col("di") * F.col("dj")).alias("dot"), F.count("*").alias("n"))
        .where(F.col("n") >= C.CF_MIN_CO_RATERS)
    )
    sims = (
        pairs.join(F.broadcast(norms.withColumnRenamed("item_idx", "i").withColumnRenamed("norm", "ni")), "i")
        .join(F.broadcast(norms.withColumnRenamed("item_idx", "j").withColumnRenamed("norm", "nj")), "j")
        .withColumn("sim", F.col("dot") / (F.col("ni") * F.col("nj"))
                    * F.col("n") / (F.col("n") + F.lit(C.CF_SHRINKAGE)))
        .where(F.col("sim") > 0)
        .select("i", "j", "sim")
    )
    both = sims.unionByName(sims.select(F.col("j").alias("i"), F.col("i").alias("j"), "sim"))
    wn = Window.partitionBy("i").orderBy(F.desc("sim"), "j")
    neighbours = (
        both.withColumn("r", F.row_number().over(wn)).where(F.col("r") <= C.CF_NEIGHBOURS)
        .select(F.col("i").alias("item_idx"), F.col("j").alias("nbr_idx"), "sim")
    )
    neighbours = write(neighbours, "gold/model_itemcf_neighbours").cache()
    hist.unpersist()
    return State(neighbours, user_mean, item_bias, mu, neighbours.count())


def predict_ratings(spark: SparkSession, st: State, test: DataFrame, train: DataFrame) -> DataFrame:
    rated = train.select("user_idx", F.col("item_idx").alias("nbr_idx"), "rating")
    knn = (
        test.select("user_idx", "item_idx")
        .join(st.neighbours, "item_idx")
        .join(rated, ["user_idx", "nbr_idx"])
        .join(st.user_mean, "user_idx")
        .groupBy("user_idx", "item_idx")
        .agg((F.sum(F.col("sim") * (F.col("rating") - F.col("mean_u"))) / F.sum(F.abs("sim"))).alias("adj"))
    )
    return (
        test.select("user_idx", "item_idx")
        .join(st.user_mean, "user_idx", "left")
        .join(st.item_bias, "item_idx", "left")
        .join(knn, ["user_idx", "item_idx"], "left")
        .select("user_idx", "item_idx", clip_rating(
            F.coalesce("mean_u", F.lit(st.global_mean))
            + F.coalesce("adj", F.coalesce("b_i", F.lit(0.0)))).alias("prediction"),
            F.col("adj").isNotNull().alias("knn_used"))
    )


def recommend(spark: SparkSession, st: State, eval_users: DataFrame, train: DataFrame) -> DataFrame:
    hist = train.join(eval_users, "user_idx", "left_semi").select(
        "user_idx", "item_idx", preference_weight().alias("w"))
    scored = (
        hist.join(st.neighbours, "item_idx")
        .groupBy("user_idx", F.col("nbr_idx").alias("item_idx"))
        .agg(F.sum(F.col("sim") * F.col("w")).alias("score"))
        .where(F.col("score") > 0)
    )
    w = Window.partitionBy("user_idx").orderBy(F.desc("score"))
    return (
        scored.join(train.select("user_idx", "item_idx"), ["user_idx", "item_idx"], "left_anti")
        .withColumn("r", F.row_number().over(w)).where(F.col("r") <= C.SCORING_CANDIDATES)
        .drop("r")
    )


def similar_items(st: State, items: DataFrame, k: int = 10) -> DataFrame:
    return (
        st.neighbours.join(items, "item_idx", "left_semi")
        .withColumn("r", F.row_number().over(Window.partitionBy("item_idx").orderBy(F.desc("sim"))))
        .where(F.col("r") <= k)
        .select("item_idx", "nbr_idx", "sim", F.col("r").alias("rank"))
    )
