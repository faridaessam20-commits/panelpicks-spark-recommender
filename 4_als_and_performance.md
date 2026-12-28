# ALS, tuning and performance

Files: `src/panelpicks/models/als.py`, `tuning.py`, `scalability.py`

## ALS

ALS gives each reader and each work a short list of hidden factors. Their product should reproduce the known ratings. It fixes the works and solves for the readers, then swaps, and repeats. Each reader can be solved separately, so the work is easy to run in parallel.

| Version | Learns | Best settings | Result |
|---|---|---|---|
| Explicit | The 1 to 5 stars | rank 48, regParam 0.15 | RMSE 0.779, NDCG@10 0.001 |
| Implicit | Liked works (4 or 5 stars) against everything else | rank 128, regParam 0.1, alpha 20 | NDCG@10 0.191 |

## Tuning

The newest 10% of the training ratings were used as validation data. The test set was never used. Tuning raised implicit ALS from 0.154 to 0.191.

## Performance

| Test | Result |
|---|---|
| 4.3 times more ratings | Item-based CF takes 3.2 times longer, explicit ALS training 2.7 times |
| 1 core to 16 cores | ALS training goes from 800 s to 122 s, 6.6 times faster |
| Raw JSON to Parquet | The same query goes from 16.9 s to 2.1 s |

These were measured on a laptop with 16 cores. The time column in the model comparison comes from a different machine with 8 cores, so do not mix them.

## Likely questions

**Why does explicit ALS have the best RMSE but the worst recommendations?** It only sees works that people chose to rate. It gives high predictions to almost unknown works: its typical recommendation has only 8 ratings.

**Is its RMSE much better than simple averages?** No: 0.779 against 0.788.

**Why is 16 cores not 16 times faster?** The cores must exchange data between steps, and some work cannot be split.

**Could more tuning help?** Probably. The best implicit settings were the largest rank and alpha that we tried, but a larger rank also takes much longer.
