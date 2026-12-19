# Evaluation and model comparison

Files: `src/panelpicks/evaluation.py`, `train_eval.py`, `cli.py`, `config.py`

## How the models are compared

* All models read the same saved split.
* RMSE and MAE use all 788,411 test ratings.
* Precision@10, Recall@10 and NDCG@10 use the same 5,000 readers. Each model ranks the whole catalogue, without the works already rated.
* A work is relevant when the reader gave it 4 or 5 stars in the test period.
* All 18 ranking scores were compared with Spark MLlib's `RankingEvaluator` and match.

## What we found

* **Best required model for recommending:** item-based CF, NDCG@10 of 0.221 against 0.036 for popularity.
* **Best overall:** the hybrid, with 0.227.
* **Best for predicting ratings:** explicit ALS, RMSE of 0.779. Averages alone give 0.788.
* **Main lesson:** a low RMSE does not mean good recommendations.

## Likely questions

**What does NDCG add to precision?** It gives more credit when the correct works are near the top of the list.

**Why are the scores so low?** Readers have few liked works in the test period, and there are about 35,600 works to choose from. A good suggestion that was never rated counts as a miss.

**Is the difference between the hybrid and item-based CF real?** Yes, but small. The 95% confidence interval over the 5,000 readers is +0.004 to +0.009.

**Was the test set used for tuning?** No. Tuning used the newest 10% of the training data.
