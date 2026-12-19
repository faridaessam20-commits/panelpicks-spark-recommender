# PanelPicks — design decisions & discussion prep

This file explains *why* every part of the pipeline is the way it is. Every team member should be able to
answer the questions at the end.

---

## 1. Dataset choice

**Goodreads Comics & Graphic Novels** (UCSD Book Graph, Wan & McAuley, RecSys 2018).

| File | Rows | Content |
|---|---|---|
| `goodreads_interactions_comics_graphic.json.gz` | 7,347,630 | user_id, book_id, is_read, rating (0–5), timestamps |
| `goodreads_books_comics_graphic.json.gz` | 89,411 | title, description, authors, popular shelves, format, year, publisher, cover … |
| `goodreads_book_authors.json.gz` | 829,529 | author id → name (shared across all Goodreads genres) |

Why it is a good (and uncommon) choice:
* > 1 M records (7.3 M), with rich item information (reader shelves, descriptions, authors) → content model possible.
* Real data-engineering problems: editions vs works, rating = 0 meaning "no rating", nested JSON, noisy tags.
* Fits on a laptop after conversion to Parquet.

## 2. Storage: why Parquet, why bronze/silver/gold

* Raw `.json.gz` is **row-based text and not splittable** → Spark reads one file with **one task**, parses every
  field of every row, every time.
* Parquet is **columnar + compressed + splittable**: Spark reads only the needed columns (column pruning), skips
  row groups with statistics (predicate push-down) and reads in parallel.
* Layers:
  * **bronze** = raw data, typed (explicit schemas), nothing removed
  * **silver** = cleaned, business-ready tables (ratings, works, users, tokens)
  * **gold** = what the models consume (train, test, evaluation users) and model outputs
* Each stage re-reads Parquet, which also **cuts Spark lineage** (no giant query plans).

## 3. Cleaning decisions

| Decision | Reason |
|---|---|
| Keep rating 1–5 only for the models | rating 0 = shelved / read without rating — no explicit opinion |
| **Editions → works** | Same comic appears as many book_ids; we don't want to recommend another edition of what you read; also merges the ratings of a work |
| Latest rating per (user, work) | A user may rate two editions or re-rate |
| Iterative **k-core** (user ≥ 5, work ≥ 10) | Every user needs history to learn from *and* a test part; very rare works can't be learned by CF/ALS. Iterated because removing works can push users below 5 |
| Integer ids | ALS requires integer user/item ids; `row_number` over sorted user_id gives contiguous, reproducible ids |
| Shelf cleaning | Shelves like `to-read`, `owned`, `kindle`, `2016-reads`, `favorites` describe the *reader's bookkeeping*, not the comic |
| Segment from shelves | Each shelf has a reader count, so shelves "vote" a work into Manga / Superhero / Indie / Non-fiction / Strips |

## 4. The split (the most important fairness rule)

* **Temporal per user**: oldest 80 % of each user's ratings → train, newest 20 % → test.
  A random split leaks the future (e.g. volume 5 rated in train, volume 2 in test).
* Every user has ≥ 1 train rating (k-core guarantees ≥ 5 ratings).
* Test works that never occur in train are dropped (no model can know them — keeps RMSE comparable).
* Split is **written once to Parquet**; all four models read the same files.
* **Evaluation users**: seeded hash-sample of 5 000 users who have ≥ 1 relevant (≥ 4★) test work. Same users for
  every model. (Scoring every user × every work for 4 models would cost hours on a laptop; 5 000 users gives a
  standard error far smaller than the gaps between models.)
* ALS hyper-parameters are tuned on a **validation slice of train** (newest 10 % of each user's train ratings) —
  the test set is never used for tuning.

## 5. Metrics

* **RMSE / MAE** — error of predicted stars on *every* test rating. RMSE punishes big errors more.
* **Precision@10** — of the 10 recommended works, how many are relevant (test rating ≥ 4).
* **Recall@10** — of the user's relevant test works, how many appear in the top 10.
* **NDCG@10** — like recall but a hit at rank 1 counts more than a hit at rank 10
  (gain 1/log2(rank+1), normalised by the best possible ordering).
* Extra: **HitRate@10** (≥ 1 hit), **Coverage@10** (share of the catalogue that is ever recommended),
  **Novelty@10** (−log2 popularity of recommended works: higher = less obvious recommendations).
* Already-rated works are never recommended. If a model returns < 10 works (e.g. a user with no liked history in CF),
  the list is filled with popular unseen works — same rule for all models, share reported.

Why accuracy numbers look "small" (e.g. Precision@10 ≈ 0.0x): each user has on average only a handful of relevant
test works among tens of thousands of candidates; a random recommender would score ≈ 0.0002. What matters is the
**relative** comparison and the lift over the popularity baseline.

## 6. Models — how each one works

### Popularity (baseline)
* Ranking = number of ≥ 4★ ratings in train. Same list for everyone (minus works already read).
* Rating = damped mean `(Σr + m·μ)/(n + m)`, m = 10 — shrinks works with few ratings toward the global mean.

### Item-based CF
* Centre every rating on the user's mean (harsh vs generous raters).
* Adjusted cosine between works over the users who rated both, × significance weight `n/(n+25)`.
* Spark: **self-join on user_idx** → (work_i, work_j) products → `groupBy` → similarity → window keeps top-50.
* Each user's newest 100 ratings only feed the similarity (a user with 2 000 ratings would create 2 M pairs).
* Rating = user mean + weighted average of the user's deviations on the neighbours of the target work.

### ALS (Spark MLlib)
* R ≈ U·Vᵀ with rank-r factors; alternately solve least squares for all users (V fixed) and all items (U fixed),
  each in parallel across the cluster; L2 regularisation `regParam`.
* Grid search rank ∈ {16, 48} × regParam ∈ {0.05, 0.15, 0.25} on the validation slice; best (48, 0.15) refit on full train.
* Top-K: user factor · all item factors, blocked matrix product on each partition, read works masked.

### ALS implicit (extra row, same MLlib class)
* `implicitPrefs=True`: a liked work (4 or 5 stars) is an observed interaction with confidence 1 + α·strength
  (strength 1 for 4 stars, 2 for 5 stars); every other work is a weak 0.
* Tuned on validation NDCG@10: which ratings to use, α ∈ {1, 5, 20}, then rank ∈ {64, 128}. Best: liked only,
  α = 20, rank 128.
* Added because explicit ALS, trained only on observed stars, ranks obscure works with a few 5★ ratings at the
  top (median 8 ratings per recommended work) → NDCG@10 0.0014. Implicit ALS: 0.191.

### Hybrid (extra)
* Scores of item-CF, implicit ALS and content are rescaled to 0..1 per reader and mixed with weights.
* 66 weight combinations tried on the validation slice. Best: 0.6 item-CF + 0.4 implicit ALS + 0 content.
* NDCG@10 0.227 vs 0.221 for item-CF (95% CI of the difference: +0.004 to +0.009).

### Content-based (TF-IDF "Shelf DNA")
* Document per work = cleaned shelves (repeated log2(1+readers) times) + description words + author token.
* Spark ML pipeline: StopWordsRemover → CountVectorizer (12 000 terms) → IDF → L2 Normalizer.
* Profile(user) = Σ (rating − 2.5) · tfidf(work) — disliked works push the profile away.
* Ranking = cosine(profile, work). Rating = user mean + similarity-weighted deviations on the 20 most similar
  rated works.
* Strength: works for brand-new works (no ratings needed) and is explainable ("because you like #seinen").

## 7. Questions the doctor may ask (with short answers)

1. **Why not a random split?** Leaks the future; temporal split simulates real use.
2. **Why is ALS RMSE the best but its top-10 the worst?** Explicit ALS is optimised for squared error on *observed*
   ratings; it never learns what readers skip, so obscure works with few 5★ ratings rise to the top. Ranking needs to
   separate read vs not-read works — the implicit-ALS objective does that (NDCG 0.0014 → 0.191).
* **Why is Item-CF the best of the four required models?** Comics are serial; ~half of the personalised hits are the next volume of a series the
   reader started, and consecutive volumes are each other's strongest co-reading neighbours.
3. **Why keep the popularity baseline?** Every other model must beat it. Comic readership is extremely long-tailed (top 10 % of works ≈ most of the
   ratings) and new readers often start with the classics (Watchmen, Maus, Saga …).
4. **Why item-based and not user-based CF?** Far fewer works than users, item neighbourhoods are more stable and
   can be pre-computed; user tastes change.
5. **Cold start?** New work: content model can still recommend it from its shelves/description. New user: popularity.
6. **What did Spark give you?** Parallel ingestion after repartitioning, distributed joins/groupBys for CF, MLlib
   ALS, the TF-IDF pipeline, Parquet I/O; the same code runs on a cluster unchanged.
7. **Why remove shelves like `to-read`?** They appear on almost every book and describe the reader, not the comic.
8. **Why collapse editions?** Otherwise "Watchmen (paperback)" and "Watchmen (absolute edition)" are different
   items, splitting their ratings and producing useless recommendations.
9. **How did you pick hyper-parameters?** ALS and the hybrid weights by search on a validation slice; CF/content constants from common
   practice (k = 50 neighbours, shrinkage 25, 12 000 terms) — listed in `config.py`.
10. **How does it scale?** See the Performance page: time vs data size, Parquet vs JSON, ALS vs number of cores.
