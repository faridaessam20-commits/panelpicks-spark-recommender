"""Stage 1 - Ingestion: raw gzipped JSON-lines  ->  Parquet (bronze layer).

A .json.gz file is NOT splittable, so Spark reads each raw file with a single
task. We read it once with an explicit schema (no expensive schema inference),
type the columns, and write columnar, snappy-compressed Parquet that every later
stage can read in parallel and with column pruning.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from . import config as C
from .spark import timed, write

INTERACTION_SCHEMA = T.StructType([
    T.StructField("user_id", T.StringType()),
    T.StructField("book_id", T.StringType()),
    T.StructField("review_id", T.StringType()),
    T.StructField("is_read", T.BooleanType()),
    T.StructField("rating", T.IntegerType()),
    T.StructField("date_added", T.StringType()),
    T.StructField("date_updated", T.StringType()),
    T.StructField("read_at", T.StringType()),
    T.StructField("started_at", T.StringType()),
])

BOOK_SCHEMA = T.StructType([
    T.StructField("book_id", T.StringType()),
    T.StructField("work_id", T.StringType()),
    T.StructField("title", T.StringType()),
    T.StructField("title_without_series", T.StringType()),
    T.StructField("description", T.StringType()),
    T.StructField("authors", T.ArrayType(T.StructType([
        T.StructField("author_id", T.StringType()),
        T.StructField("role", T.StringType()),
    ]))),
    T.StructField("popular_shelves", T.ArrayType(T.StructType([
        T.StructField("count", T.StringType()),
        T.StructField("name", T.StringType()),
    ]))),
    T.StructField("publisher", T.StringType()),
    T.StructField("num_pages", T.StringType()),
    T.StructField("publication_year", T.StringType()),
    T.StructField("average_rating", T.StringType()),
    T.StructField("ratings_count", T.StringType()),
    T.StructField("text_reviews_count", T.StringType()),
    T.StructField("language_code", T.StringType()),
    T.StructField("country_code", T.StringType()),
    T.StructField("format", T.StringType()),
    T.StructField("is_ebook", T.StringType()),
    T.StructField("series", T.ArrayType(T.StringType())),
    T.StructField("image_url", T.StringType()),
    T.StructField("url", T.StringType()),
])

AUTHOR_SCHEMA = T.StructType([
    T.StructField("author_id", T.StringType()),
    T.StructField("name", T.StringType()),
    T.StructField("average_rating", T.StringType()),
    T.StructField("ratings_count", T.StringType()),
])


def _goodreads_ts(col: str):
    """'Tue Oct 17 08:13:53 -0700 2017' -> timestamp (weekday dropped)."""
    c = F.col(col)
    ts = F.when(F.length(c) > 10, F.to_timestamp(F.expr(f"substring({col}, 5)"),
                                                    "MMM dd HH:mm:ss Z yyyy"))
    # a few user-typed dates are impossible (year 0001, 2100 ...): treat them as missing
    return F.when(F.year(ts).between(1990, 2030), ts)


def _int(col: str):
    return F.when(F.col(col).rlike(r"^\d+$"), F.col(col).cast("int"))


def _blank_to_null(c):
    return F.when(c != "", c)


def _raw(name: str) -> str:
    return (C.RAW_DIR / C.RAW_FILES[name]).as_posix()


def ingest_interactions(spark: SparkSession) -> DataFrame:
    df = (
        spark.read.schema(INTERACTION_SCHEMA).json(_raw("interactions"))
        .select(
            "user_id",
            F.col("book_id").cast("int").alias("book_id"),
            F.col("is_read"),
            F.col("rating").cast("tinyint").alias("rating"),
            (F.col("review_id").isNotNull()).alias("has_review_id"),
            _goodreads_ts("date_added").alias("date_added"),
            _goodreads_ts("date_updated").alias("date_updated"),
            _goodreads_ts("read_at").alias("read_at"),
            _goodreads_ts("started_at").alias("started_at"),
        )
        .repartition(C.SHUFFLE_PARTITIONS)  # one task -> many: parallel from here on
    )
    return write(df, "bronze/interactions")


def ingest_books(spark: SparkSession) -> DataFrame:
    df = spark.read.schema(BOOK_SCHEMA).json(_raw("books")).select(
        F.col("book_id").cast("int").alias("book_id"),
        _int("work_id").alias("work_id"),
        F.trim("title").alias("title"),
        F.trim("title_without_series").alias("title_without_series"),
        "description",
        F.expr("transform(authors, a -> cast(a.author_id as int))").alias("author_ids"),
        F.expr("transform(filter(popular_shelves, s -> s.count rlike '^[0-9]+$'), "
               "s -> named_struct('name', lower(s.name), 'count', cast(s.count as int)))"
               ).alias("shelves"),
        F.trim("publisher").alias("publisher"),
        _int("num_pages").alias("num_pages"),
        _int("publication_year").alias("publication_year"),
        F.col("average_rating").cast("double").alias("gr_average_rating"),
        _int("ratings_count").alias("gr_ratings_count"),
        _int("text_reviews_count").alias("gr_text_reviews_count"),
        _blank_to_null(F.col("language_code")).alias("language_code"),
        _blank_to_null(F.lower(F.trim("format"))).alias("format"),
        (F.col("is_ebook") == "true").alias("is_ebook"),
        F.size("series").alias("n_series"),
        "image_url",
        "url",
    )
    return write(df, "bronze/books")


def ingest_authors(spark: SparkSession) -> DataFrame:
    df = spark.read.schema(AUTHOR_SCHEMA).json(_raw("authors")).select(
        F.col("author_id").cast("int").alias("author_id"),
        F.trim("name").alias("author_name"),
        F.col("average_rating").cast("double").alias("author_avg_rating"),
        _int("ratings_count").alias("author_ratings_count"),
    )
    return write(df, "bronze/authors")


def run(spark: SparkSession) -> dict:
    with timed("ingest.interactions"):
        inter = ingest_interactions(spark)
        n_inter = inter.count()
    with timed("ingest.books"):
        books = ingest_books(spark)
        n_books = books.count()
    with timed("ingest.authors"):
        n_authors = ingest_authors(spark).count()
    stats = {"raw_interactions": n_inter, "raw_books": n_books, "raw_authors": n_authors}
    print("[PanelPicks] bronze:", stats)
    return stats
