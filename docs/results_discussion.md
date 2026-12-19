The numbers below come from the full run.

**Best of the four required models at recommending: item-based CF**, with an NDCG@10 of 0.221 against 0.036 for popularity, about 6 times higher.

* **Comics are read in series.** After volume 3 of *Saga*, the next comic is often volume 4. Item-based CF links works that the same readers rated in a similar way, and volumes of one series are strongly linked. About 47% of its correct recommendations continue a series that the reader had already started.
* **The test rewards this**, because it asks what the reader did next.

**The hybrid (extra) is slightly better: 0.227.** It mixes 60% item-based CF with 40% implicit ALS. The content-based model was also offered to the mix, but the validation data gave it a weight of 0. The gain over item-based CF is only 3%. It is small but not luck: over the 5,000 test readers, the 95% confidence interval of the difference is +0.004 to +0.009.

**Content-based comes close (0.184).** The tags that readers wrote describe comics well. It is also the only model that could recommend a new comic that nobody has rated yet.

**Best at predicting ratings: explicit ALS**, with an RMSE of 0.779. This needs care, though: the reader's average corrected by the work's average, with no model at all, already gives 0.788. ALS improves on it by only about 1%, and the other models do not beat it on RMSE. Most ratings are 4 or 5 stars, so the averages are hard to beat. On MAE, item-based CF is best (0.579, against 0.598 for the averages).

**Why does explicit ALS predict well but recommend worst (0.001)?** It learns only from works that people chose to rate, so it never learns what a reader would not pick. It gives high predictions to almost unknown works: its typical recommendation has only 8 ratings. Implicit ALS learns "liked" against "everything else" and reaches 0.191. This is the main lesson of the project: **a low RMSE does not mean good recommendations.**

**Reading the scores fairly.** A precision of 0.09 looks low, but readers have few liked works in their test period, and the models choose from about 35,600 works. A good suggestion that the reader never rated also counts as a miss. The scores are useful for comparing models, not as the real share of good recommendations.
