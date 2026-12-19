"""Stage 6 - Train the four models (plus implicit ALS and the hybrid) on gold/train,
evaluate all of them on gold/test with the same metrics, and export what the
dashboard needs. Hyper-parameters come from the tuning stage (tuning.py).
"""
from __future__ import annotations

import time

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from . import config as C
from .evaluation import check_against_mllib, ranking_metrics, rating_metrics
from .models import als, content, hybrid, item_cf, popularity
from .models.common import rank_and_fill
from .spark import read, save_json, save_result, timed, write
from .tuning import best_params

MODEL_KEYS = ["popularity", "item_cf", "als", "content", "als_implicit", "hybrid"]
MODEL_NAMES = {"popularity": popularity.NAME, "item_cf": item_cf.NAME, "als": als.NAME,
               "content": content.NAME, "als_implicit": als.NAME_IMPLICIT, "hybrid": hybrid.NAME}
SERIES = r"\(([^()#]+?),?\s*#[\d.]+\)\s*$"      # "Saga, Vol. 4 (Saga, #4)" -> "Saga"


def _rating_eval(pred: DataFrame, test: DataFrame) -> dict:
    joined = test.select("user_idx", "item_idx", "rating").join(
        pred.select("user_idx", "item_idx", "prediction"), ["user_idx", "item_idx"])
    return rating_metrics(joined)


def evaluate_model(spark: SparkSession, key: str, train: DataFrame, test: DataFrame,
                   eval_users: DataFrame, n_catalog: int):
    """Fit one model, compute every metric, return (metrics row, state, recs).

    The hybrid reads the candidate scores that the CF, implicit ALS and content
    models saved, so it must run after them; its time covers the blending only.
    """
    row: dict = {}
    params = best_params()
    t0 = time.perf_counter()
    with timed(f"model.{key}.fit"):
        if key == "popularity":
            st = popularity.fit(spark, train)
        elif key == "item_cf":
            st = item_cf.fit(spark, train)
            row["similar_pairs_kept"] = st.n_pairs
        elif key == "als":
            st = als.fit(spark, train, params["als"])
            row["params"] = st.params
        elif key == "als_implicit":
            st = als.fit_implicit(spark, train, params["als_implicit"])
            row["params"] = st.params
        elif key == "hybrid":
            st = hybrid.State(params["hybrid"])
            row["params"] = st.weights
        else:
            st = content.fit(spark, train)
            row["vocabulary"] = len(st.vocab)
    row["fit_seconds"] = round(time.perf_counter() - t0, 1)

    t1 = time.perf_counter()
    with timed(f"model.{key}.predict_ratings"):
        if key == "popularity":
            pred = popularity.predict_ratings(spark, st, test)
        elif key == "item_cf":
            pred = item_cf.predict_ratings(spark, st, test, train).cache()
            row["knn_coverage"] = pred.agg(F.avg(F.col("knn_used").cast("double"))).first()[0]
        elif key == "als":
            pred = als.predict_ratings(spark, st, test)
        elif key == "content":
            pred = content.predict_ratings(spark, st, test, train)
        else:
            pred = None  # implicit ALS and the hybrid output preference scores, not star ratings
        if pred is not None:
            row.update(_rating_eval(pred, test))
        else:
            row.update({"RMSE": float("nan"), "MAE": float("nan"), "n_predictions": 0})
    row["predict_seconds"] = round(time.perf_counter() - t1, 1)

    t2 = time.perf_counter()
    with timed(f"model.{key}.recommend"):
        if key == "hybrid":
            parts = {p: read(spark, f"gold/scored_{p}") for p in hybrid.PARTS}
            scored = hybrid.blend(hybrid.candidates(parts), st.weights)
        else:
            module = {"popularity": popularity, "item_cf": item_cf, "als": als, "content": content,
                      "als_implicit": als}[key]
            scored = module.recommend(spark, st, eval_users, train)
            if key in hybrid.PARTS:
                scored = write(scored, f"gold/scored_{key}")
        recs, filled = rank_and_fill(spark, scored, eval_users, train, C.K)
        row.update(ranking_metrics(recs, test, eval_users, train, n_catalog, C.K))
        row["filled_with_popular_pct"] = 100.0 * filled
    row["recommend_seconds"] = round(time.perf_counter() - t2, 1)
    row["total_seconds"] = round(time.perf_counter() - t0, 1)
    return row, st, recs


def averages_only(train: DataFrame, test: DataFrame) -> dict:
    """Reference for RMSE/MAE: reader mean + how far the work is from its readers' means. No model."""
    mean_u = train.groupBy("user_idx").agg(F.avg("rating").alias("mean_u"))
    bias = (train.join(mean_u, "user_idx").groupBy("item_idx")
            .agg((F.sum(F.col("rating") - F.col("mean_u")) / (F.count("*") + F.lit(C.POP_DAMPING))).alias("b_i")))
    pred = (test.join(mean_u, "user_idx").join(bias, "item_idx")
            .withColumn("prediction", F.least(F.lit(5.0), F.greatest(F.lit(1.0), F.col("mean_u") + F.col("b_i")))))
    return rating_metrics(pred)


def explain_models(spark: SparkSession, train: DataFrame, test: DataFrame, eval_users: DataFrame,
                   all_recs: dict) -> pd.DataFrame:
    """Numbers behind "why does the winner win": what kind of works each model recommends."""
    series = read(spark, "silver/items").select(
        "item_idx", F.nullif(F.lower(F.trim(F.regexp_extract("title", SERIES, 1))), F.lit("")).alias("series"))
    counts = train.groupBy("item_idx").agg(F.count("*").alias("n_train"))
    top50 = popularity.popularity_ranking(train).where(F.col("pop_rank") <= 50).select("item_idx", F.lit(1).alias("top50"))
    started = (train.join(eval_users, "user_idx", "left_semi").join(series, "item_idx")
               .where(F.col("series").isNotNull()).select("user_idx", "series").distinct()
               .withColumn("started", F.lit(1)))
    liked = test.where(F.col("rating") >= C.RELEVANCE_THRESHOLD).select("user_idx", "item_idx", F.lit(1).alias("hit"))
    rows = []
    for key, recs in all_recs.items():
        r = (recs.join(series, "item_idx", "left").join(counts, "item_idx", "left").join(top50, "item_idx", "left")
             .join(started, ["user_idx", "series"], "left").join(liked, ["user_idx", "item_idx"], "left")
             .fillna(0, ["started", "hit", "top50"]))
        m = r.agg(F.percentile_approx("n_train", 0.5).alias("median_ratings"),
                  F.avg("top50").alias("top50"), F.avg("started").alias("series"),
                  F.sum("hit").alias("hits"), F.sum(F.col("hit") * F.col("started")).alias("series_hits")).first()
        rows.append({"model_key": key, "model": MODEL_NAMES[key],
                     "median_ratings_of_recommended": m["median_ratings"],
                     "share_top50_popular": m["top50"], "share_continues_series": m["series"], "hits": m["hits"],
                     "share_of_hits_continuing_series": (m["series_hits"] / m["hits"]) if m["hits"] else None})
    return pd.DataFrame(rows)


def _demo_users(train: DataFrame, eval_users: DataFrame, n: int = 300) -> DataFrame:
    """Readers with a medium-sized history: the most interesting to show live."""
    counts = train.join(eval_users, "user_idx", "left_semi").groupBy("user_idx").count()
    return (counts.where(F.col("count").between(15, 150))
            .orderBy(F.xxhash64("user_idx", F.lit(7))).limit(n).select("user_idx"))


def export_dashboard(spark: SparkSession, train: DataFrame, test: DataFrame, eval_users: DataFrame,
                     all_recs: dict, states: dict) -> None:
    items = read(spark, "silver/items")
    catalog = items.join(train.select("item_idx").distinct(), "item_idx", "left_semi").select(
        "item_idx", "title", "author_name", "segment", "publication_year", "publisher",
        "n_ratings", "mean_rating", "image_url", "url")
    save_result(catalog.toPandas(), "dashboard/items.parquet")

    demo = _demo_users(train, eval_users).cache()
    save_result(
        train.join(demo, "user_idx", "left_semi").select("user_idx", "item_idx", "rating", "ts")
        .toPandas(), "dashboard/demo_train.parquet")
    save_result(
        test.join(demo, "user_idx", "left_semi").select("user_idx", "item_idx", "rating", "ts")
        .toPandas(), "dashboard/demo_test.parquet")
    frames = []
    for key, recs in all_recs.items():
        frames.append(recs.join(demo, "user_idx", "left_semi").withColumn("model", F.lit(key)).toPandas())
    save_result(pd.concat(frames, ignore_index=True), "dashboard/demo_recs.parquet")
    dna = content.profile_terms(spark, states["content"], train, demo).toPandas()
    save_result(dna, "dashboard/demo_shelf_dna.parquet")

    # "more like this": 1,500 most-rated works, content neighbours vs CF neighbours
    top_items = items.orderBy(F.desc("n_ratings")).limit(1500).select("item_idx").repartition(8)
    sim_c = content.similar_items(spark, states["content"], top_items).withColumn("model", F.lit("content"))
    sim_cf = item_cf.similar_items(states["item_cf"], top_items).withColumn("model", F.lit("item_cf"))
    save_result(sim_c.unionByName(sim_cf).toPandas(), "dashboard/similar_items.parquet")


def run(spark: SparkSession, models: list[str] | None = None, export: bool = True) -> pd.DataFrame:
    train = read(spark, "gold/train").cache()
    test = read(spark, "gold/test").cache()
    eval_users = read(spark, "gold/eval_users").cache()
    n_catalog = train.select("item_idx").distinct().count()
    print(f"[PanelPicks] train={train.count():,} test={test.count():,} "
          f"eval_users={eval_users.count():,} catalogue={n_catalog:,}")

    rows, checks, states, all_recs = [], [], {}, {}
    for key in models or MODEL_KEYS:
        row, st, recs = evaluate_model(spark, key, train, test, eval_users, n_catalog)
        row = {"model_key": key, "model": MODEL_NAMES[key], **row}
        print("[PanelPicks] RESULT", row, flush=True)
        rows.append(row)
        states[key] = st
        all_recs[key] = write(recs, f"gold/recs_{key}")
        mllib = check_against_mllib(all_recs[key], test, eval_users)
        for metric, value in mllib.items():
            checks.append({"model": MODEL_NAMES[key], "metric": metric, "ours": row[metric], "mllib": value})
            assert abs(value - row[metric]) < 1e-9, f"{key} {metric}: ours {row[metric]} vs MLlib {value}"
    print(f"[PanelPicks] all {len(checks)} ranking scores match Spark MLlib's RankingEvaluator")

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in rows])
    save_result(table, "model_comparison.csv")
    save_json(rows, "model_comparison.json")
    save_result(pd.DataFrame(checks), "metric_check.csv")
    save_json(averages_only(train, test), "averages_only.json")
    save_result(explain_models(spark, train, test, eval_users, all_recs), "model_insights.csv")
    if export and set(MODEL_KEYS) <= set(states):
        with timed("export.dashboard"):
            export_dashboard(spark, train, test, eval_users, all_recs, states)
    return table
