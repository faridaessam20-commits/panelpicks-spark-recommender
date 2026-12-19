"""Central configuration for the PanelPicks pipeline.

Every stage reads its paths and hyper-parameters from here, so the whole
pipeline (and every model) always uses the same split, the same K and the same
relevance threshold. Most values can be overridden with environment variables
so the same code runs locally, on Colab or on Databricks.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PP_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
LAKE_DIR = DATA_DIR / "lake"          # Parquet "data lake": bronze / silver / gold
# silver/gold can be redirected (the scalability experiment writes its own copies)
WORK_LAKE_DIR = LAKE_DIR
RESULTS_DIR = Path(os.environ.get("PP_RESULTS_DIR", ROOT / "results"))

TUNING_FILE = RESULTS_DIR / "tuning.json"      # the demo also reads the settings of the full run

RAW_FILES = {
    "interactions": "goodreads_interactions_comics_graphic.json.gz",
    "books": "goodreads_books_comics_graphic.json.gz",
    "authors": "goodreads_book_authors.json.gz",
}
DOWNLOAD_BASE = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads"
DOWNLOAD_URLS = {
    "interactions": f"{DOWNLOAD_BASE}/byGenre/{RAW_FILES['interactions']}",
    "books": f"{DOWNLOAD_BASE}/byGenre/{RAW_FILES['books']}",
    "authors": f"{DOWNLOAD_BASE}/{RAW_FILES['authors']}",
}

# --------------------------------------------------------------------------- spark
SPARK_MASTER = os.environ.get("PP_SPARK_MASTER", "local[*]")
DRIVER_MEMORY = os.environ.get("PP_DRIVER_MEMORY", "8g")
SHUFFLE_PARTITIONS = int(os.environ.get("PP_SHUFFLE_PARTITIONS", "32"))

# --------------------------------------------------------------------------- data
SEED = 42
MIN_RATINGS_PER_USER = 5     # k-core: users need >= 5 ratings (so test has >= 1)
MIN_RATINGS_PER_ITEM = 10    # k-core: works need >= 10 ratings
KCORE_ROUNDS = 4
# Fraction of users kept (used by the scalability experiment, 1.0 = everything)
USER_FRACTION = float(os.environ.get("PP_USER_FRACTION", "1.0"))

# Live demo (`run_pipeline.py demo`): a small sample, written to its own folders
DEMO_FRACTION = float(os.environ.get("PP_DEMO_FRACTION", "0.1"))
DEMO_EVAL_USERS = 1000

# --------------------------------------------------------------------------- split / evaluation
TEST_FRACTION = 0.20         # temporal, per user: the newest 20% of each user's ratings
VALIDATION_FRACTION = 0.10   # carved from train (newest 10%) only for ALS tuning
K = 10
RELEVANCE_THRESHOLD = 4      # a test rating >= 4 counts as a "relevant" item
N_EVAL_USERS = int(os.environ.get("PP_EVAL_USERS", "5000"))
N_TUNE_USERS = 2000          # validation readers used to tune the ranking models

# --------------------------------------------------------------------------- models
POP_DAMPING = 10             # Bayesian damping for "highest rated" prediction
CF_MAX_HISTORY = int(os.environ.get("PP_CF_MAX_HISTORY", "100"))
CF_MIN_CO_RATERS = 3
CF_SHRINKAGE = 25.0          # significance weighting n / (n + shrink)
CF_NEIGHBOURS = 50
# explicit ALS: tried by tuning.py on the validation slice; the default is used when tuning was never run
ALS_GRID = {"rank": [16, 48], "regParam": [0.05, 0.15, 0.25]}
ALS_DEFAULT = {"rank": 48, "regParam": 0.15}
ALS_MAX_ITER = 12
# implicit ALS: signal "all" = every rating counts, weighted by its stars;
#               signal "liked" = only ratings >= 4, weighted 1 or 2
ALS_IMPLICIT = {"signal": "all", "rank": 64, "regParam": 0.1, "alpha": 5.0}
ALS_IMPLICIT_GRID = {"signal": ["all", "liked"], "alpha": [1.0, 5.0, 20.0], "rank": [64, 128]}
HYBRID_WEIGHTS = {"item_cf": 0.4, "als_implicit": 0.4, "content": 0.2}
HYBRID_STEP = 0.1            # weights tried: every combination in steps of 0.1 that sums to 1
CONTENT_VOCAB = 12000
CONTENT_MIN_DF = 3
CONTENT_KNN = 20             # neighbours used for content-based rating prediction
SCORING_CANDIDATES = 300     # how many items to pull per user before filling to K

# Goodreads shelves that describe reading *status* or *ownership*, not content.
# They are removed before building the content (TF-IDF) model.
GENERIC_SHELVES = {
    "to-read", "currently-reading", "read", "favorites", "favourites", "owned",
    "books-i-own", "own", "my-books", "my-library", "library", "default",
    "wish-list", "wishlist", "to-buy", "kindle", "ebook", "ebooks", "e-book",
    "e-books", "audiobook", "audiobooks", "audio", "owned-books", "i-own",
    "my-collection", "collection", "re-read", "reread", "abandoned", "dnf",
    "did-not-finish", "unfinished", "on-hold", "maybe", "to-read-owned",
    "tbr", "want-to-read", "borrowed", "library-books", "physical", "paperback",
    "hardcover", "have", "own-it", "books", "all", "default-shelf", "home",
    "favorite", "faves", "fav", "favs", "loved", "5-stars", "4-stars",
    "3-stars", "2-stars", "1-star", "five-stars", "kindle-unlimited", "netgalley",
    "arc", "arcs", "giveaway", "gift", "read-in-school", "school", "shelfari-wishlist",
    "shelfari-favorites", "need-to-buy", "bought", "sold", "for-sale", "donated",
}
