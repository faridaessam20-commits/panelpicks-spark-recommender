# Data loading, cleaning, exploration and split

Files: `scripts/download_data.py`, `src/panelpicks/ingest.py`, `clean.py`, `eda.py`, `split.py`

## What this part does

1. Downloads three compressed JSON files: 7,347,630 interactions, 89,411 books and 829,529 authors.
2. Reads them with a fixed schema and saves them as Parquet (*bronze*).
3. Cleans the data (*silver*) and explores it.
4. Makes one train/test split that every model uses (*gold*).

After cleaning: 4,130,080 ratings, 100,463 readers and 35,682 works. Only 0.12% of all possible reader and work pairs have a rating.

## Main decisions

| Decision | Reason |
|---|---|
| Use only ratings from 1 to 5 | A rating of 0 means "on a shelf, not rated" |
| Merge editions into works | Nobody needs the Kindle edition of a comic they already read |
| Keep the latest rating per reader and work | People change their rating |
| Readers need 5 ratings, works need 10 | Less is too little to learn from and test on |
| Remove shelves such as `to-read` and `owned` | They describe the reader, not the comic |
| Split by time: oldest 80% train, newest 20% test | The models must predict what comes next, as in real use |

Train has 3,340,045 ratings and test has 788,411.

## Likely questions

**Why not a random split?** A model could learn from volume 5 and then "predict" volume 2. That uses the future.

**Why Parquet?** It is read by column and in parallel. The same query takes 2.1 s instead of 16.9 s on the raw JSON.

**Why repeat the minimum-ratings filter?** Removing a rare work can leave a reader with fewer than 5 ratings, so both limits are checked again, up to 4 rounds.

**What does the long tail show?** The top 10% of works receive 63% of the ratings.
