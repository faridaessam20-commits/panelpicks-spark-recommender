"""Stage 3 - Exploratory data analysis.

Every aggregation runs in Spark; only the final, small result tables (a few
hundred rows at most) are converted to pandas and saved under results/eda/ for
the dashboard and the report.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from . import config as C
from .clean import _NOISE_SHELF
from .spark import read, save_json, save_result, timed

BINS = [(1, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 249), (250, 499), (500, 10**9)]


def _binned(df: DataFrame, col: str) -> DataFrame:
    expr = None
    for lo, hi in BINS:
        label = f"{lo}+" if hi >= 10**9 else f"{lo}-{hi}"
        cond = F.col(col).between(lo, hi)
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    order = None
    for i, (lo, hi) in enumerate(BINS):
        cond = F.col(col).between(lo, hi)
        order = F.when(cond, F.lit(i)) if order is None else order.when(cond, F.lit(i))
    return (df.withColumn("bucket", expr).withColumn("order", order)
            .groupBy("bucket", "order").count().orderBy("order").drop("order"))


def run(spark: SparkSession) -> dict:
    with timed("eda"):
        bronze = read(spark, "bronze/interactions")
        ratings = read(spark, "silver/ratings")
        users = read(spark, "silver/users")
        items = read(spark, "silver/items")

        # ---- 1. what kind of interactions exist in the raw data?
        kinds = bronze.select(
            F.when(F.col("rating") > 0, "rated (1-5 stars)")
            .when(F.col("is_read"), "read, no rating")
            .otherwise("shelved only (to-read / wish-list)").alias("kind")
        ).groupBy("kind").count().orderBy(F.desc("count")).toPandas()
        save_result(kinds, "eda/interaction_kinds.csv")

        # ---- 2. rating distribution (clean data)
        save_result(ratings.groupBy("rating").count().orderBy("rating").toPandas(), "eda/rating_distribution.csv")

        # ---- 3. activity over time
        save_result(
            ratings.groupBy(F.year("ts").alias("year")).agg(F.count("*").alias("ratings"),
                                                            F.avg("rating").alias("mean_rating"))
            .where(F.col("year").between(2005, 2017)).orderBy("year").toPandas(),
            "eda/activity_by_year.csv")

        # ---- 4. heavy tails: ratings per user / per work
        save_result(_binned(users, "n_ratings").toPandas(), "eda/user_activity.csv")
        save_result(_binned(items, "n_ratings").toPandas(), "eda/item_popularity.csv")

        # ---- 5. long tail curve: % of ratings covered by the top x% of works
        n_items = items.count()
        total = ratings.count()
        w = Window.orderBy(F.desc("n_ratings"), "item_idx").rowsBetween(Window.unboundedPreceding, 0)
        curve = (
            items.select("item_idx", "n_ratings")
            .withColumn("cum", F.sum("n_ratings").over(w))
            .withColumn("rank", F.row_number().over(Window.orderBy(F.desc("n_ratings"), "item_idx")))
            .withColumn("item_pct", 100.0 * F.col("rank") / n_items)
            .withColumn("ratings_pct", 100.0 * F.col("cum") / total)
            .where((F.col("rank") % max(1, n_items // 200) == 0) | (F.col("rank") == n_items))
            .select("item_pct", "ratings_pct").toPandas()
        )
        save_result(curve, "eda/long_tail.csv")

        # ---- 6. comic traditions (segments)
        seg = (
            ratings.join(items.select("item_idx", "segment"), "item_idx")
            .groupBy("segment")
            .agg(F.countDistinct("item_idx").alias("works"), F.count("*").alias("ratings"),
                 F.avg("rating").alias("mean_rating"),
                 F.avg((F.col("rating") == 5).cast("double")).alias("five_star_share"))
            .orderBy(F.desc("ratings")).toPandas()
        )
        save_result(seg, "eda/segments.csv")
        save_result(
            ratings.join(items.select("item_idx", "segment"), "item_idx")
            .groupBy("segment", "rating").count().orderBy("segment", "rating").toPandas(),
            "eda/segment_rating_distribution.csv")

        # ---- 7. reader "tribes": how loyal are readers to one tradition?
        per_user_seg = (
            ratings.join(items.select("item_idx", "segment"), "item_idx")
            .groupBy("user_idx", "segment").count()
        )
        wu = Window.partitionBy("user_idx")
        tribes = (
            per_user_seg.withColumn("share", F.col("count") / F.sum("count").over(wu))
            .withColumn("r", F.row_number().over(wu.orderBy(F.desc("count"), "segment")))
            .withColumn("n_segments", F.count("*").over(wu))
            .where("r = 1")
        )
        save_result(
            tribes.groupBy(F.col("segment").alias("dominant_segment"))
            .agg(F.count("*").alias("users"), F.avg("share").alias("avg_loyalty"),
                 F.avg("n_segments").alias("avg_segments_read")).orderBy(F.desc("users")).toPandas(),
            "eda/reader_tribes.csv")
        crossover = per_user_seg.groupBy("user_idx").agg(
            F.max((F.col("segment") == "Manga & Manhwa").cast("int")).alias("m"),
            F.max((F.col("segment") == "Superhero").cast("int")).alias("s"),
        ).agg(F.avg((F.col("m") * F.col("s")).cast("double")).alias("both"),
              F.avg(F.col("m").cast("double")).alias("manga"),
              F.avg(F.col("s").cast("double")).alias("superhero")).first().asDict()

        # ---- 8. most used content shelves
        shelves = (
            items.select(F.explode("shelves").alias("s"))
            .select(F.col("s.name").alias("shelf"), F.col("s.count").alias("count"))
            .where(~F.col("shelf").rlike(_NOISE_SHELF) & ~F.col("shelf").isin(list(C.GENERIC_SHELVES)))
            .groupBy("shelf").agg(F.sum("count").alias("readers"), F.count("*").alias("works"))
            .orderBy(F.desc("readers")).limit(40).toPandas()
        )
        save_result(shelves, "eda/top_shelves.csv")

        # ---- 9. catalogue: publication years, formats, editions
        save_result(items.where(F.col("publication_year").between(1930, 2017))
                    .groupBy("publication_year").count().orderBy("publication_year").toPandas(),
                    "eda/publication_years.csv")
        save_result(items.groupBy(F.coalesce("format", F.lit("unknown")).alias("format"))
                    .count().orderBy(F.desc("count")).limit(12).toPandas(), "eda/formats.csv")

        # ---- 10. top works
        cols = ["item_idx", "title", "author_name", "segment", "publication_year",
                "n_ratings", "mean_rating", "image_url", "url"]
        save_result(items.orderBy(F.desc("n_ratings")).select(*cols).limit(30).toPandas(),
                    "eda/most_rated.csv")
        save_result(items.where(F.col("n_ratings") >= 200).orderBy(F.desc("mean_rating"))
                    .select(*cols).limit(30).toPandas(), "eda/best_rated.csv")

        # ---- 11. summary numbers
        u = users.agg(F.count("*"), F.avg("n_ratings"), F.expr("percentile_approx(n_ratings, 0.5)"),
                      F.max("n_ratings")).first()
        it = items.agg(F.avg("n_ratings"), F.expr("percentile_approx(n_ratings, 0.5)"),
                       F.max("n_ratings"), F.sum("n_editions")).first()
        summary = {
            "raw_interactions": bronze.count(),
            "raw_users": bronze.select("user_id").distinct().count(),
            "raw_books": read(spark, "bronze/books").count(),
            "ratings": total,
            "users": int(u[0]),
            "works": n_items,
            "editions_collapsed": int(it[3]),
            "density_pct": 100.0 * total / (int(u[0]) * n_items),
            "mean_rating": ratings.agg(F.avg("rating")).first()[0],
            "ratings_per_user_mean": u[1], "ratings_per_user_median": u[2], "ratings_per_user_max": u[3],
            "ratings_per_work_mean": it[0], "ratings_per_work_median": it[1], "ratings_per_work_max": it[2],
            "share_users_read_manga": crossover["manga"],
            "share_users_read_superhero": crossover["superhero"],
            "share_users_read_both": crossover["both"],
        }
        save_json(summary, "eda/summary.json")
    print("[PanelPicks] EDA summary:", {k: summary[k] for k in ("ratings", "users", "works", "density_pct")})
    return summary
