"""Stage 2 - Cleaning & preparation  (bronze -> silver).

Key decisions (each one is explained in the report):

1. Editions -> works.  Goodreads stores every edition (paperback, hardcover,
   Kindle, translation, omnibus ...) as a separate book_id, but they all belong
   to one *work_id*.  A recommender that suggests "the Kindle edition of the
   book you just rated" is useless, so ratings are re-keyed to the work and the
   most-rated edition becomes the representative (title, cover, shelves).
2. Explicit feedback only for the models: rating 1-5.  rating = 0 means "shelved
   but not rated" (to-read, currently reading ...); it is kept in bronze and used
   in the EDA ("wish-list" signal) but not as a rating.
3. One rating per (user, work): the latest one wins (users re-rate / rate two
   editions of the same work).
4. Iterative k-core filtering: users >= 5 ratings, works >= 10 ratings. Removing
   rare works can push users under the threshold, so it is repeated until stable.
5. Shelf-based segment ("comic tradition"): manga, superhero, comic strips,
   graphic non-fiction or graphic novel/indie, voted by the readers' own shelves.
6. Text for the content model: cleaned reader shelves (weighted by how many
   readers used them), description words and the author token.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from . import config as C
from .spark import read, timed, write

SEGMENT_PATTERNS = {
    "Manga & Manhwa": r"manga|manhwa|manhua|shoujo|shojo|shonen|shounen|seinen|josei|yaoi|anime|light-novel",
    "Superhero": r"superhero|super-hero|marvel|^dc|dc-comics|batman|x-men|spider-man|avengers|justice-league|superman",
    "Comic strips & humour": r"comic-strip|comic-strips|strips|webcomic|web-comic|calvin|peanuts|garfield|cartoon",
    "Graphic non-fiction": r"memoir|non-fiction|nonfiction|biography|autobiography|history|journalism|essays",
}
DEFAULT_SEGMENT = "Graphic novels & indie"
SEGMENT_MIN_SHARE = 0.02
_MIXED_SHELF = r"comic|graphic|gn|(?<!light-)novel|book"

# shelves that look like reading-status / bookkeeping rather than content
_NOISE_SHELF = (
    r"(^\d+$)|(^read-?(in-)?\d{2,4})|(\d{4})|to-?read|currently|wish|kindle|library|"
    r"(^|-)own(ed)?($|-)|buy|borrow|favou?rite|default|tbr|dnf|re-?read|audio|e-?book|"
    r"netgalley|giveaway|abandon|unfinished|^my-|-shelf$|^shelf|stars?$|^\d-|series-to"
)


def _works(books: DataFrame) -> DataFrame:
    """One row per work: the most-rated edition is the representative."""
    w = Window.partitionBy("work_id").orderBy(F.desc_nulls_last("gr_ratings_count"), "book_id")
    return (
        books.where(F.col("work_id").isNotNull())
        .withColumn("rn", F.row_number().over(w))
        .withColumn("n_editions", F.count("*").over(Window.partitionBy("work_id")))
        .where("rn = 1")
        .drop("rn")
    )


def _content_shelves(col: str = "shelves") -> F.Column:
    """Shelves that describe the comic (reading-status / ownership shelves removed)."""
    generic = F.array(*[F.lit(g) for g in C.GENERIC_SHELVES])
    return F.filter(col, lambda s: ~s["name"].rlike(_NOISE_SHELF) & ~F.array_contains(generic, s["name"]))


def _shelf_matcher(pattern: str, exclude_mixed: bool):
    if exclude_mixed:
        return lambda s: s["name"].rlike(pattern) & ~s["name"].rlike(_MIXED_SHELF)
    return lambda s: s["name"].rlike(pattern)


def _segment_expr() -> F.Column:
    """Vote for a segment using the reader shelves (weighted by shelf counts).

    * catch-all shelves such as 'comics-manga' or 'graphic-novels-manga' are put
      on every kind of comic, so they cannot vote for Manga;
    * the winning segment needs >= SEGMENT_MIN_SHARE of all content-shelf votes,
      otherwise the work stays in the general 'Graphic novels & indie' bucket.
    """
    shelves = _content_shelves()
    total = F.aggregate(shelves, F.lit(0).cast("long"), lambda acc, s: acc + s["count"])
    votes = []
    for seg, pattern in SEGMENT_PATTERNS.items():
        cond = _shelf_matcher(pattern, exclude_mixed=(seg == "Manga & Manhwa"))
        votes.append(F.struct(
            F.aggregate(F.filter(shelves, cond), F.lit(0).cast("long"), lambda acc, s: acc + s["count"]).alias("v"),
            F.lit(seg).alias("seg"),
        ))
    best = F.array_max(F.array(*votes))
    return F.when((best["v"] > 0) & (best["v"] >= F.lit(SEGMENT_MIN_SHARE) * total),
                  best["seg"]).otherwise(F.lit(DEFAULT_SEGMENT))


def kcore(ratings: DataFrame, min_user: int, min_item: int, rounds: int) -> DataFrame:
    for i in range(rounds):
        before = ratings.count()
        items_ok = ratings.groupBy("item_idx").count().where(F.col("count") >= min_item).select("item_idx")
        ratings = ratings.join(items_ok, "item_idx", "left_semi")
        users_ok = ratings.groupBy("user_id").count().where(F.col("count") >= min_user).select("user_id")
        ratings = ratings.join(users_ok, "user_id", "left_semi").localCheckpoint()
        after = ratings.count()
        print(f"[PanelPicks]   k-core round {i + 1}: {before:,} -> {after:,} ratings")
        if after == before:
            break
    return ratings


def build_item_tokens(items: DataFrame) -> DataFrame:
    """Bag-of-words per work for the TF-IDF content model.

    * shelf tokens: 'graphic-novels' -> 'shelf_graphic_novels', repeated
      round(log2(1 + readers_count)) times so popular shelves weigh more
    * description words (letters only, >= 3 chars; stop words removed later)
    * author token 'author_<id>' (repeated 3x: same creator is a strong signal)
    """
    shelf_tokens = F.flatten(F.transform(
        _content_shelves(),
        lambda s: F.array_repeat(
            F.concat(F.lit("shelf_"), F.regexp_replace(
                F.translate(s["name"], "áàâãäéèêëíìîïóòôõöúùûüñç", "aaaaaeeeeiiiiooooouuuunc"),
                r"[^a-z0-9]+", "_")),
            F.greatest(F.lit(1), F.round(F.log2(F.lit(1) + s["count"])).cast("int")),
        ),
    ))
    desc_tokens = F.filter(
        F.split(F.lower(F.regexp_replace(F.coalesce("description", F.lit("")), r"<[^>]+>", " ")),
                r"[^a-z]+"),
        lambda t: F.length(t) >= 3,
    )
    author_tokens = F.when(
        F.col("main_author_id").isNotNull(),
        F.array_repeat(F.concat(F.lit("author_"), F.col("main_author_id").cast("string")), 3),
    ).otherwise(F.array().cast("array<string>"))
    return items.select(
        "item_idx",
        shelf_tokens.alias("shelf_tokens"),
        desc_tokens.alias("desc_tokens"),
        author_tokens.alias("author_tokens"),
    )


def run(spark: SparkSession) -> dict:
    with timed("clean.works"):
        books = read(spark, "bronze/books")
        authors = read(spark, "bronze/authors")
        edition_to_work = books.where(F.col("work_id").isNotNull()).select("book_id", F.col("work_id"))
        works = (
            _works(books)
            .withColumn("main_author_id", F.col("author_ids")[0])
            .join(authors.select(F.col("author_id").alias("main_author_id"), "author_name"),
                  "main_author_id", "left")
            .withColumn("segment", _segment_expr())
        )

    with timed("clean.ratings"):
        inter = read(spark, "bronze/interactions")
        if C.USER_FRACTION < 1.0:
            inter = inter.where(
                (F.abs(F.xxhash64("user_id", F.lit(C.SEED))) % 10000) < int(C.USER_FRACTION * 10000))
        rated = (
            inter.where(F.col("rating").between(1, 5))
            .join(F.broadcast(edition_to_work), "book_id")
            .withColumn("ts", F.coalesce("date_updated", "date_added"))
            .where(F.col("ts").isNotNull())
        )
        w = Window.partitionBy("user_id", "work_id").orderBy(F.desc("ts"))
        dedup = (
            rated.withColumn("rn", F.row_number().over(w)).where("rn = 1")
            .select("user_id", F.col("work_id").alias("item_idx"), F.col("rating").cast("int"),
                    "ts", "is_read")
        )
        n_before_kcore = dedup.count()
        ratings = kcore(dedup, C.MIN_RATINGS_PER_USER, C.MIN_RATINGS_PER_ITEM, C.KCORE_ROUNDS)

        # Contiguous integer user ids (required by ALS); ordered so ids are reproducible
        users = (
            ratings.groupBy("user_id").agg(F.count("*").alias("n_ratings"),
                                           F.avg("rating").alias("mean_rating"))
            .withColumn("user_idx", F.row_number().over(Window.orderBy("user_id")) - 1)
        )
        users = write(users, "silver/users")
        ratings = write(
            ratings.join(users.select("user_id", "user_idx"), "user_id")
            .select("user_idx", "item_idx", "rating", "ts", "is_read"),
            "silver/ratings",
        )

    with timed("clean.items"):
        item_stats = ratings.groupBy("item_idx").agg(
            F.count("*").alias("n_ratings"), F.avg("rating").alias("mean_rating"))
        items = (
            works.withColumnRenamed("work_id", "item_idx")
            .join(item_stats, "item_idx")
            .select("item_idx", "book_id", "title", "title_without_series", "description",
                    "main_author_id", "author_name", "publisher", "num_pages", "publication_year",
                    "language_code", "format", "n_editions", "segment", "shelves",
                    "gr_average_rating", "gr_ratings_count", "n_ratings", "mean_rating",
                    "image_url", "url")
        )
        items = write(items, "silver/items")
        write(build_item_tokens(items), "silver/item_tokens")

    stats = {
        "ratings_before_kcore": n_before_kcore,
        "ratings": ratings.count(),
        "users": users.count(),
        "items": items.count(),
    }
    stats["density_pct"] = 100.0 * stats["ratings"] / (stats["users"] * stats["items"])
    print("[PanelPicks] silver:", stats)
    return stats
