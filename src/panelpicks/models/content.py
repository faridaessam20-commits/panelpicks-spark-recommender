"""Model 4 - Content-based filtering with TF-IDF "Shelf DNA".

Item representation (Spark ML pipeline):
    reader shelves (weighted)  +  description words  +  author token
      -> StopWordsRemover -> CountVectorizer -> IDF -> L2 Normalizer
Goodreads shelves are tags written by thousands of readers ("seinen",
"cyberpunk", "graphic-memoir", "batman" ...), so they describe a comic far
better than its blurb; IDF down-weights tags that every comic has.

Ranking: the user profile is the weighted sum of the TF-IDF vectors of the works
they rated (weight = rating - 2.5, so disliked works push the profile away);
every unseen work is scored by cosine similarity to that profile.
Rating prediction: item-kNN in content space - the user's mean plus the
similarity-weighted deviation of their ratings on the 20 most similar works
they have rated.

The item matrix is small (works x vocabulary, sparse) and is broadcast once;
each Spark partition scores its block of users with one sparse matrix product.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import IDF, CountVectorizer, Normalizer, SQLTransformer, StopWordsRemover
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from scipy import sparse

from .. import config as C
from ..spark import read
from .common import PRED_SCHEMA, REC_SCHEMA, user_histories

NAME = "Content-based (TF-IDF)"

DOMAIN_STOPWORDS = [
    "book", "books", "volume", "volumes", "vol", "edition", "collects", "collecting",
    "collected", "issue", "issues", "series", "new", "one", "two", "story", "stories",
    "comic", "comics", "graphic", "novel", "novels", "first", "also", "world", "now",
    "time", "life", "will", "can", "get", "must", "even", "back", "like", "just",
    "way", "years", "year", "find", "finds", "takes", "make", "makes", "together",
]


@dataclass
class State:
    pipeline: PipelineModel
    item_ids: np.ndarray
    X: sparse.csr_matrix          # items x vocab, L2-normalised TF-IDF
    vocab: list


def _pipeline() -> Pipeline:
    return Pipeline(stages=[
        StopWordsRemover(inputCol="desc_tokens", outputCol="desc_clean",
                         stopWords=StopWordsRemover.loadDefaultStopWords("english") + DOMAIN_STOPWORDS),
        SQLTransformer(statement="SELECT *, concat(shelf_tokens, desc_clean, author_tokens) AS doc FROM __THIS__"),
        CountVectorizer(inputCol="doc", outputCol="tf", vocabSize=C.CONTENT_VOCAB, minDF=C.CONTENT_MIN_DF),
        IDF(inputCol="tf", outputCol="tfidf"),
        Normalizer(inputCol="tfidf", outputCol="vec", p=2.0),
    ])


def fit(spark: SparkSession, train: DataFrame) -> State:
    items_in_train = train.select("item_idx").distinct()
    tokens = read(spark, "silver/item_tokens").join(items_in_train, "item_idx", "left_semi")
    pipe = _pipeline().fit(tokens)
    vecs = pipe.transform(tokens).select("item_idx", "vec").orderBy("item_idx").collect()
    vocab = pipe.stages[2].vocabulary
    ids = np.array([r["item_idx"] for r in vecs], dtype=np.int64)
    rows, cols, vals = [], [], []
    for p, r in enumerate(vecs):
        v = r["vec"]
        rows.extend([p] * len(v.indices))
        cols.extend(v.indices.tolist())
        vals.extend(v.values.tolist())
    X = sparse.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(len(ids), len(vocab)))
    print(f"[PanelPicks]   content matrix: {X.shape[0]:,} works x {X.shape[1]:,} terms, nnz={X.nnz:,}")
    return State(pipe, ids, X, list(vocab))


def _broadcast(spark: SparkSession, st: State):
    sc = spark.sparkContext
    return sc.broadcast(st.item_ids), sc.broadcast(st.X)


def recommend(spark: SparkSession, st: State, eval_users: DataFrame, train: DataFrame) -> DataFrame:
    b_ids, b_X = _broadcast(spark, st)
    n = C.SCORING_CANDIDATES

    def score_partition(rows):
        ids, X = b_ids.value, b_X.value
        pos = {int(x): p for p, x in enumerate(ids)}
        rows = list(rows)
        for s in range(0, len(rows), 128):
            block = rows[s:s + 128]
            r_i, c_i, w = [], [], []
            for bi, r in enumerate(block):
                for it, rt in zip(r["items"], r["ratings"]):
                    if it in pos:
                        r_i.append(bi); c_i.append(pos[it]); w.append(rt - 2.5)
            W = sparse.csr_matrix((np.array(w, dtype=np.float32), (r_i, c_i)), shape=(len(block), X.shape[0]))
            P = W @ X                                   # user profiles (b x vocab)
            norms = np.sqrt(np.asarray(P.multiply(P).sum(axis=1)).ravel()) + 1e-9
            S = (P @ X.T).toarray() / norms[:, None]    # cosine(profile, item)
            for bi, r in enumerate(block):
                row = S[bi]
                seen = [pos[x] for x in r["items"] if x in pos]
                row[seen] = -np.inf
                top = np.argpartition(-row, min(n, len(row) - 1))[:n]
                for t in top:
                    if np.isfinite(row[t]) and row[t] > 0:
                        yield (int(r["user_idx"]), int(ids[t]), float(row[t]))

    hist = user_histories(train, eval_users).repartition(C.SHUFFLE_PARTITIONS)
    return spark.createDataFrame(hist.rdd.mapPartitions(score_partition), REC_SCHEMA)


def predict_ratings(spark: SparkSession, st: State, test: DataFrame, train: DataFrame) -> DataFrame:
    b_ids, b_X = _broadcast(spark, st)
    knn = C.CONTENT_KNN

    def predict_partition(rows):
        ids, X = b_ids.value, b_X.value
        pos = {int(x): p for p, x in enumerate(ids)}
        for r in rows:
            mean = float(r["mean_rating"])
            h_items = [pos[x] for x in r["items"] if x in pos]
            h_dev = np.array([rt - mean for x, rt in zip(r["items"], r["ratings"]) if x in pos], dtype=np.float32)
            t_items = r["test_items"]
            t_pos = [pos.get(x, -1) for x in t_items]
            valid = [p for p in t_pos if p >= 0]
            sims = (X[valid] @ X[h_items].T).toarray() if valid and h_items else None
            vi = 0
            for item, p in zip(t_items, t_pos):
                pred = mean
                if p >= 0 and sims is not None:
                    srow = sims[vi]
                    vi += 1
                    k = min(knn, len(srow))
                    top = np.argpartition(-srow, k - 1)[:k]
                    top = top[srow[top] > 0]
                    if len(top):
                        pred = mean + float(srow[top] @ h_dev[top] / srow[top].sum())
                yield (int(r["user_idx"]), int(item), float(min(5.0, max(1.0, pred))))

    test_lists = test.groupBy("user_idx").agg(F.collect_list("item_idx").alias("test_items"))
    rows = user_histories(train).join(test_lists, "user_idx").repartition(C.SHUFFLE_PARTITIONS * 2)
    return spark.createDataFrame(rows.rdd.mapPartitions(predict_partition), PRED_SCHEMA)


# ----------------------------------------------------------------------------- explainability helpers
def profile_terms(spark: SparkSession, st: State, train: DataFrame, users: DataFrame, n_terms: int = 12):
    """Top TF-IDF terms of each user's profile ('Shelf DNA') for the dashboard."""
    b_ids, b_X = _broadcast(spark, st)
    b_vocab = spark.sparkContext.broadcast(st.vocab)

    def part(rows):
        ids, X, vocab = b_ids.value, b_X.value, b_vocab.value
        pos = {int(x): p for p, x in enumerate(ids)}
        for r in rows:
            idx = [pos[x] for x in r["items"] if x in pos]
            w = np.array([rt - 2.5 for x, rt in zip(r["items"], r["ratings"]) if x in pos], dtype=np.float32)
            if not idx:
                continue
            prof = np.asarray(X[idx].T @ w).ravel()     # weighted sum of item vectors
            top = np.argsort(-prof)[:n_terms]
            yield (int(r["user_idx"]), [vocab[t] for t in top if prof[t] > 0],
                   [float(prof[t]) for t in top if prof[t] > 0])

    schema = T.StructType([T.StructField("user_idx", T.IntegerType()),
                           T.StructField("terms", T.ArrayType(T.StringType())),
                           T.StructField("weights", T.ArrayType(T.DoubleType()))])
    return spark.createDataFrame(user_histories(train, users).rdd.mapPartitions(part), schema)


def similar_items(spark: SparkSession, st: State, items: DataFrame, k: int = 10) -> DataFrame:
    b_ids, b_X = _broadcast(spark, st)

    def part(rows):
        ids, X = b_ids.value, b_X.value
        pos = {int(x): p for p, x in enumerate(ids)}
        rows = [r for r in rows if int(r["item_idx"]) in pos]
        for s in range(0, len(rows), 256):
            block = rows[s:s + 256]
            P = [pos[int(r["item_idx"])] for r in block]
            S = (X[P] @ X.T).toarray()
            for bi, r in enumerate(block):
                S[bi, P[bi]] = -1
                top = np.argsort(-S[bi])[:k]
                for rank, t in enumerate(top, 1):
                    yield (int(r["item_idx"]), int(ids[t]), float(S[bi, t]), rank)

    schema = T.StructType([T.StructField("item_idx", T.IntegerType()), T.StructField("nbr_idx", T.IntegerType()),
                           T.StructField("sim", T.DoubleType()), T.StructField("rank", T.IntegerType())])
    return spark.createDataFrame(items.select("item_idx").rdd.mapPartitions(part), schema)
