# Popularity, item-based collaborative filtering and performance

Files: `src/panelpicks/models/popularity.py`, `item_cf.py`, `common.py`, `src/panelpicks/scalability.py`

## Popularity

Everyone gets the works with the most ratings of 4 or 5 stars, without those they have already rated. The predicted rating is the average of the work, pulled towards the overall average when the work has few ratings.

## Item-based CF

Two works are similar when the same readers rated them in the same way.

1. Subtract each reader's average, because some people rate high and others low.
2. Join the ratings with themselves on the reader, to get every pair of works rated by the same person.
3. Compute the cosine similarity of each pair, and lower it when few readers rated both.
4. Keep the 50 most similar works for each work.
5. Recommend works that are similar to many that the reader rated highly.

## Results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| Popularity | 0.879 | 0.705 | 0.018 | 0.046 | 0.036 |
| Item-based CF | 0.838 | 0.579 | 0.085 | 0.247 | 0.221 |

## Performance

| Test | Result |
|---|---|
| 4.3 times more ratings | Item-based CF takes 3.2 times longer, explicit ALS training 2.7 times |
| 1 core to 16 cores | ALS training goes from 800 s to 122 s, 6.6 times faster |
| Raw JSON to Parquet | The same query goes from 16.9 s to 2.1 s |

These were measured on a laptop with 16 cores. The time column in the model comparison comes from a different machine with 8 cores, so do not mix them.

## Likely questions

**Why is item-based CF the slowest step?** Joining the ratings with themselves creates every pair of works rated by the same reader. A reader with n ratings creates about n²/2 pairs, which is why only the newest 100 ratings per reader are used.

**Why does time grow more slowly than the data?** Part of every Spark job is a fixed cost: planning, starting tasks and moving data.

**Why is 16 cores not 16 times faster?** The cores must exchange data between steps, and some work cannot be split.

**Is Parquet smaller?** Not here (431 MB against 387 MB), because the raw files are already strongly compressed. The gain is speed.


**Why is item-based CF the best required model for recommending?** Comics come in series. About 47% of its correct recommendations continue a series that the reader had started.

**Why item-based and not user-based?** There are fewer works (35,682) than readers (100,463), and similarities between works change slowly.

**Why only 100 ratings per reader for the similarities?** A reader with 2,000 ratings creates about 2 million pairs. The limit keeps the join affordable.

**Why is its RMSE not the best?** For 21% of the test ratings the reader had rated no similar work, so the model falls back to averages.
