"""Stage 8 - Performance & scalability analysis.

Three experiments for the report:

1. Data size  : re-run clean -> split -> all models on 25/50/75/100% of the
                users (hash-sampled, so each sample is a superset of the smaller
                one) and time every stage.
2. Storage    : the same scan + aggregation on the raw .json.gz vs the Parquet
                bronze table (why the project stores everything as Parquet).
3. Parallelism: ALS training time with 1, 2, 4, 8 ... local cores
                (each run is a separate Spark application).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from . import clean, split
from . import config as C
from .ingest import INTERACTION_SCHEMA
from .spark import read, save_result
from .train_eval import MODEL_KEYS, evaluate_model
from .tuning import best_params


def data_size_experiment(spark: SparkSession, fractions=(0.25, 0.5, 0.75, 1.0),
                         n_eval: int = 2000) -> pd.DataFrame:
    saved = (C.USER_FRACTION, C.WORK_LAKE_DIR, C.N_EVAL_USERS)
    rows = []
    try:
        for f in fractions:
            C.USER_FRACTION = f
            C.WORK_LAKE_DIR = C.DATA_DIR / "lake_scaling" / f"users_{int(f * 100)}pct"
            C.N_EVAL_USERS = n_eval
            row = {"user_fraction": f}
            t = time.perf_counter()
            s = clean.run(spark)
            row["clean_seconds"] = round(time.perf_counter() - t, 1)
            row.update({"ratings": s["ratings"], "users": s["users"], "works": s["items"]})
            t = time.perf_counter()
            split.run(spark)
            row["split_seconds"] = round(time.perf_counter() - t, 1)
            train = read(spark, "gold/train").cache()
            test = read(spark, "gold/test").cache()
            eval_users = read(spark, "gold/eval_users").cache()
            n_catalog = train.select("item_idx").distinct().count()
            for key in MODEL_KEYS:
                m, _, _ = evaluate_model(spark, key, train, test, eval_users, n_catalog)
                row[f"{key}_fit_seconds"] = m["fit_seconds"]
                row[f"{key}_total_seconds"] = m["total_seconds"]
                row[f"{key}_NDCG@{C.K}"] = m[f"NDCG@{C.K}"]
                row[f"{key}_RMSE"] = m["RMSE"]
            train.unpersist(); test.unpersist(); eval_users.unpersist()
            rows.append(row)
            print("[PanelPicks] SCALING", row)
            save_result(pd.DataFrame(rows), "scalability_data_size.csv")
    finally:
        C.USER_FRACTION, C.WORK_LAKE_DIR, C.N_EVAL_USERS = saved
    return pd.DataFrame(rows)


def storage_experiment(spark: SparkSession, repeats: int = 2) -> pd.DataFrame:
    def bench(label, make_df):
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            make_df().groupBy("rating").agg(F.countDistinct("user_id")).collect()
            best = min(best, time.perf_counter() - t)
        return {"format": label, "seconds": round(best, 2)}

    raw = (C.RAW_DIR / C.RAW_FILES["interactions"]).as_posix()
    rows = [
        bench("JSON.gz (raw, 1 task)", lambda: spark.read.schema(INTERACTION_SCHEMA).json(raw)),
        bench("Parquet (bronze, columnar)", lambda: read(spark, "bronze/interactions")),
    ]
    raw_mb = os.path.getsize(raw) / 1e6
    pq_mb = sum(f.stat().st_size for f in (C.LAKE_DIR / "bronze" / "interactions").rglob("*.parquet")) / 1e6
    rows[0]["size_mb"], rows[1]["size_mb"] = round(raw_mb, 1), round(pq_mb, 1)
    df = pd.DataFrame(rows)
    save_result(df, "scalability_storage.csv")
    print("[PanelPicks] STORAGE\n", df)
    return df


def als_fit_once() -> None:
    """Child process: fit ALS once on gold/train and print the wall time."""
    from pyspark.ml.recommendation import ALS

    from .spark import get_spark
    spark = get_spark("PanelPicks-ALS-cores")
    train = read(spark, "gold/train").select("user_idx", "item_idx", "rating").cache()
    train.count()
    p = best_params()["als"]
    t = time.perf_counter()
    ALS(userCol="user_idx", itemCol="item_idx", ratingCol="rating", rank=p["rank"],
        regParam=p["regParam"], maxIter=C.ALS_MAX_ITER, seed=C.SEED).fit(train).itemFactors.count()
    print(f"ALS_FIT_SECONDS={time.perf_counter() - t:.2f}")
    spark.stop()


def cores_experiment(cores=(1, 2, 4, 8, 16)) -> pd.DataFrame:
    rows = []
    for n in cores:
        if n > (os.cpu_count() or 1):
            continue
        env = {**os.environ, "PP_SPARK_MASTER": f"local[{n}]"}
        out = subprocess.run([sys.executable, "-m", "panelpicks.cli", "als-fit-once"], env=env,
                             capture_output=True, text=True, cwd=str(C.ROOT / "src"))
        secs = [line.split("=")[1] for line in out.stdout.splitlines() if line.startswith("ALS_FIT_SECONDS=")]
        if not secs:
            print(out.stderr[-2000:])
            continue
        rows.append({"cores": n, "als_fit_seconds": float(secs[0])})
        print("[PanelPicks] CORES", rows[-1])
    df = pd.DataFrame(rows)
    if len(df):
        df["speedup"] = df["als_fit_seconds"].iloc[0] / df["als_fit_seconds"]
    save_result(df, "scalability_cores.csv")
    return df
