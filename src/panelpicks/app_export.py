"""Stage 7 - Export the trained models in a compact form for the Comic Shop app.

The app makes LIVE recommendations for someone who is not in the dataset (they
just pick a few comics they loved), so it needs the models themselves, not the
pre-computed lists:

    cf_neighbours.parquet       Item-CF: top-30 similar works per work (from gold)
    content_neighbours.parquet  Content TF-IDF: top-30 similar works per work
    als_factors.npz             implicit-ALS item factors (fold-in a new reader)
    hybrid_weights.json         how the hybrid mixes the three models
    item_tags.parquet           top reader shelves + short blurb per work

All heavy lifting (similarities, factorisation, tag cleaning) runs in Spark;
the app only does small lookups / one tiny least-squares solve per request.
"""
from __future__ import annotations

import numpy as np
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from . import config as C
from .clean import _content_shelves
from .models import als, content
from .spark import read, save_json, save_result, timed
from .tuning import best_params

TOP_K = 30


def run(spark: SparkSession) -> dict:
    train = read(spark, "gold/train").cache()
    out = {}

    with timed("app.cf_neighbours"):
        cf = (read(spark, "gold/model_itemcf_neighbours")
              .withColumn("rank", F.row_number().over(
                  Window.partitionBy("item_idx").orderBy(F.desc("sim"), "nbr_idx")))
              .where(F.col("rank") <= TOP_K))
        pdf = cf.toPandas()
        save_result(pdf, "app/cf_neighbours.parquet")
        out["cf_pairs"] = len(pdf)

    with timed("app.content_neighbours"):
        st = content.fit(spark, train)
        items = spark.createDataFrame([(int(i),) for i in st.item_ids], "item_idx int").repartition(16)
        pdf = content.similar_items(spark, st, items, k=TOP_K).toPandas()
        save_result(pdf, "app/content_neighbours.parquet")
        out["content_pairs"] = len(pdf)

    with timed("app.als_factors"):
        p = best_params()["als_implicit"]
        f = als.fit_implicit(spark, train, p).model.itemFactors.orderBy("id").collect()
        path = C.RESULTS_DIR / "app" / "als_factors.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, item_ids=np.array([r["id"] for r in f], dtype=np.int64),
                            factors=np.array([r["features"] for r in f], dtype=np.float32),
                            reg=np.float32(p["regParam"]), alpha=np.float32(p["alpha"]),
                            signal=np.array(p["signal"]))
        out["als_items"] = len(f)
        save_json(best_params()["hybrid"], "app/hybrid_weights.json")

    with timed("app.item_tags"):
        save_result(_tags(spark).toPandas(), "app/item_tags.parquet")

    train.unpersist()
    print("[PanelPicks] app export:", out)
    return out


def _tags(spark: SparkSession):
    items = read(spark, "silver/items").withColumn("cs", _content_shelves())
    return items.select(
        "item_idx",
        F.expr("transform(slice(array_sort(cs, (a, b) -> case when a.count > b.count then -1 "
               "when a.count < b.count then 1 else 0 end), 1, 15), s -> s.name)").alias("tags"),
        F.substring(F.trim(F.regexp_replace(F.coalesce("description", F.lit("")), r"<[^>]+>|\s+", " ")),
                    1, 280).alias("blurb"),
    )
