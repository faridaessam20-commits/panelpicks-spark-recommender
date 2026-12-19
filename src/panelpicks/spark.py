"""SparkSession factory, Parquet lake helpers and a small stage timer."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from . import config as C

_TIMINGS: list[dict] = []


def _windows_setup() -> None:
    """On Windows, find a 64-bit JDK 17 and Hadoop's winutils automatically.

    Looks in ~/tools (jdk-17*/ and hadoop/bin/winutils.exe) when JAVA_HOME /
    HADOOP_HOME are not already set, so `python run_pipeline.py all` just works.
    """
    tools = Path.home() / "tools"
    if not os.environ.get("JAVA_HOME"):
        jdks = sorted(tools.glob("jdk-17*"))
        if jdks:
            os.environ["JAVA_HOME"] = str(jdks[-1])
    if not os.environ.get("HADOOP_HOME") and (tools / "hadoop" / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(tools / "hadoop")
    for home in ("JAVA_HOME", "HADOOP_HOME"):
        if os.environ.get(home):
            os.environ["PATH"] = str(Path(os.environ[home]) / "bin") + os.pathsep + os.environ.get("PATH", "")


def get_spark(app_name: str = "PanelPicks") -> SparkSession:
    """Create (or reuse) the SparkSession used by every stage."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    if platform.system() == "Windows":
        _windows_setup()
    if platform.system() == "Windows" and not os.environ.get("HADOOP_HOME"):
        print(
            "[PanelPicks] WARNING: HADOOP_HOME is not set. On Windows Spark needs "
            "winutils.exe/hadoop.dll to WRITE Parquet. See README > Windows setup.",
            file=sys.stderr,
        )
    builder = (
        SparkSession.builder.appName(app_name)
        .master(C.SPARK_MASTER)
        .config("spark.driver.memory", C.DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", str(C.SHUFFLE_PARTITIONS))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
        # old shuffle and checkpoint files are only deleted after a Java clean-up; every 30 min is too
        # rare for a long run and can fill the disk
        .config("spark.cleaner.periodicGC.interval", "3min")
        .config("spark.sql.parquet.datetimeRebaseModeInWrite", "CORRECTED")
        .config("spark.sql.parquet.int96RebaseModeInWrite", "CORRECTED")
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED")
        .config("spark.sql.parquet.int96RebaseModeInRead", "CORRECTED")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# --------------------------------------------------------------------------- Parquet lake
def lake_path(name: str) -> str:
    """bronze/xxx, silver/xxx, gold/xxx -> absolute posix path inside the lake."""
    base = C.LAKE_DIR if name.startswith("bronze/") else C.WORK_LAKE_DIR
    return (base / name).as_posix()


def write(df: DataFrame, name: str, partition_by: list[str] | None = None) -> DataFrame:
    """Persist a DataFrame as Parquet and return the re-read (lazy) DataFrame.

    Re-reading from Parquet cuts the lineage, so later stages start from the
    columnar file instead of re-running the whole upstream plan.
    """
    writer = df.write.mode("overwrite")
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    writer.parquet(lake_path(name))
    return read(df.sparkSession, name)


def read(spark: SparkSession, name: str) -> DataFrame:
    return spark.read.parquet(lake_path(name))


# --------------------------------------------------------------------------- results (small, already-aggregated outputs)
def save_result(pdf, name: str) -> Path:
    """Save a SMALL aggregated pandas frame (Spark output) for the dashboard."""
    path = C.RESULTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if name.endswith(".csv"):
        pdf.to_csv(path, index=False)
    else:
        pdf.to_parquet(path, index=False)
    return path


def save_json(obj, name: str) -> Path:
    path = C.RESULTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- timing
@contextmanager
def timed(stage: str, **extra):
    """Measure wall-clock time of a stage; results go to results/timings.json."""
    t0 = time.perf_counter()
    print(f"[PanelPicks] >>> {stage} ...", flush=True)
    yield
    secs = round(time.perf_counter() - t0, 2)
    _TIMINGS.append({"stage": stage, "seconds": secs, **extra})
    print(f"[PanelPicks] <<< {stage} done in {secs:.1f}s", flush=True)


def timings() -> list[dict]:
    return list(_TIMINGS)


def reset_timings() -> None:
    _TIMINGS.clear()
