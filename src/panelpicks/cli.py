"""Command line entry point:  python run_pipeline.py <stage> [<stage> ...]

Stages (in order):  ingest  clean  eda  split  tune  train  app  storage  scaling  cores
Shortcuts:          all      = ingest clean eda split tune train app
                    perf     = storage scaling cores
                    full     = all + perf
                    demo     = clean eda split train app on a small sample of the readers,
                               written to data/lake_demo and results_demo (ingest runs first if needed)
"""
from __future__ import annotations

import argparse
import json
import os
import time

from . import config as C

ORDER = ["ingest", "clean", "eda", "split", "tune", "train", "app", "storage", "scaling", "cores"]
SHORTCUTS = {
    "all": ["ingest", "clean", "eda", "split", "tune", "train", "app"],
    "perf": ["storage", "scaling", "cores"],
    "full": ORDER,
    "demo": ["clean", "eda", "split", "train", "app"],
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="PanelPicks - Spark recommender pipeline")
    ap.add_argument("stages", nargs="+", help=f"one or more of {ORDER} or {list(SHORTCUTS)}")
    ap.add_argument("--models", default=None, help="comma list for the train stage, e.g. als,content")
    args = ap.parse_args(argv)

    if args.stages == ["als-fit-once"]:
        from .scalability import als_fit_once
        als_fit_once()
        return

    stages: list[str] = []
    for s in args.stages:
        stages += SHORTCUTS.get(s, [s])
    if "demo" in args.stages:
        if len(args.stages) > 1 and args.stages != ["ingest", "demo"]:
            ap.error("demo can only be combined with ingest")
        use_demo_settings()
        if not bronze_ready():
            stages = ["ingest", *stages]
    unknown = [s for s in stages if s not in ORDER]
    if unknown:
        ap.error(f"unknown stage(s): {unknown}")

    run_stages(stages, models=args.models.split(",") if args.models else None)


def bronze_ready() -> bool:
    return all((C.LAKE_DIR / "bronze" / t / "_SUCCESS").exists() for t in ("interactions", "books", "authors"))


def use_demo_settings() -> None:
    """Small sample for a live demo, in its own folders so the full results are never overwritten."""
    C.USER_FRACTION = C.DEMO_FRACTION
    C.N_EVAL_USERS = C.DEMO_EVAL_USERS
    C.WORK_LAKE_DIR = C.DATA_DIR / "lake_demo"
    C.RESULTS_DIR = C.RESULTS_DIR.parent / "results_demo"
    print(f"[PanelPicks] demo: {C.USER_FRACTION:.0%} of the readers, results in {C.RESULTS_DIR}")


def run_stages(stages: list[str], models: list[str] | None = None, stop: bool = True) -> None:
    """Run the stages in pipeline order and record their times in pipeline_run.json."""
    from . import app_export, clean, eda, ingest, scalability, split, train_eval, tuning
    from .spark import get_spark, reset_timings, save_json, timings

    spark = get_spark()
    report = {"spark_version": spark.version, "master": C.SPARK_MASTER, "stages": {}}
    t0 = time.perf_counter()
    for stage in [s for s in ORDER if s in stages]:
        ts = time.perf_counter()
        if stage == "ingest":
            report["stages"]["ingest"] = ingest.run(spark)
        elif stage == "clean":
            report["stages"]["clean"] = clean.run(spark)
        elif stage == "eda":
            eda.run(spark)
        elif stage == "split":
            report["stages"]["split"] = split.run(spark)
        elif stage == "tune":
            report["stages"]["tune"] = tuning.run(spark)
        elif stage == "train":
            print(train_eval.run(spark, models=models).to_string())
        elif stage == "app":
            report["stages"]["app"] = app_export.run(spark)
        elif stage == "storage":
            scalability.storage_experiment(spark)
        elif stage == "scaling":
            scalability.data_size_experiment(spark)
        elif stage == "cores":
            spark.stop()          # every measurement starts its own Spark application
            scalability.cores_experiment()
        report["stages"].setdefault(stage, {})
        if isinstance(report["stages"][stage], dict):
            report["stages"][stage]["wall_seconds"] = round(time.perf_counter() - ts, 1)
    report["total_seconds"] = round(time.perf_counter() - t0, 1)
    report["timings"] = timings()
    reset_timings()

    report["cpu_count"] = os.cpu_count()
    report["driver_memory"] = C.DRIVER_MEMORY
    path = C.RESULTS_DIR / "pipeline_run.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.setdefault("stages", {}).update(report["stages"])
    previous.update({k: v for k, v in report.items() if k != "stages"})
    previous["timings_by_stage"] = {**previous.get("timings_by_stage", {}),
                                    **{t["stage"]: t["seconds"] for t in report["timings"]}}
    save_json(previous, "pipeline_run.json")
    print(f"[PanelPicks] finished {stages} in {report['total_seconds']:.0f}s")
    if stop:
        spark.stop()


if __name__ == "__main__":
    main()
