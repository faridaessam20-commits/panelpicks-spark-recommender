# ALS and tuning

Files: `src/panelpicks/models/als.py`, `tuning.py`

## ALS

ALS gives each reader and each work a short list of hidden factors. Their product should reproduce the known ratings. It fixes the works and solves for the readers, then swaps, and repeats. Each reader can be solved separately, so the work is easy to run in parallel.

| Version | Learns | Best settings | Result |
|---|---|---|---|
| Explicit | The 1 to 5 stars | rank 48, regParam 0.15 | RMSE 0.779, NDCG@10 0.001 |
| Implicit | Liked works (4 or 5 stars) against everything else | rank 128, regParam 0.1, alpha 20 | NDCG@10 0.191 |

## Tuning

All settings were chosen on validation data: the newest 10% of each reader's training ratings. The test set was never used.

* Explicit ALS: rank 16 or 48, regParam 0.05, 0.15 or 0.25. Best: rank 48 and 0.15 (validation RMSE 0.762).
* Implicit ALS: all ratings or liked only, alpha 1, 5 or 20 at rank 64, then rank 128. Best: liked only, alpha 20, rank 128 (validation NDCG@10 0.215, against 0.184 at rank 64).
* Ranking was tuned on 2,000 validation readers. Tuning took about 43 minutes.
* Tuning raised implicit ALS on the test from 0.154 to 0.191.

## Likely questions

**Why does explicit ALS have the best RMSE but the worst recommendations?** It only sees works that people chose to rate. It gives high predictions to almost unknown works: its typical recommendation has only 8 ratings.

**Is its RMSE much better than simple averages?** No: 0.779 against 0.788.

**What does alpha do?** It sets how much more a liked work counts than a work the reader never touched.

**Why not tune on the test set?** Then the test would no longer measure how the model does on new data.

**Could more tuning help?** Probably. The best rank was the largest we tried, but a larger rank also takes much longer.
