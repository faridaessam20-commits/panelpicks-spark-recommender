# Content-based filtering and the hybrid model

Files: `src/panelpicks/models/content.py`, `hybrid.py`

## Content-based

Each work is described by the tags that readers gave it, the words of its description, and its author.

1. TF-IDF (Spark ML) gives rare words a high weight and common words a low one.
2. The taste of a reader is the sum of the works they rated. Low ratings count as negative.
3. Recommend the works closest to that taste, using cosine similarity.

## Hybrid (extra model)

It mixes the scores of several models. Each score is first rescaled to 0..1 for each reader. We tried 66 combinations of item-based CF, implicit ALS and content-based on the validation data. The best was **60% item-based CF, 40% implicit ALS and 0% content-based**.

## Results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| Content-based | 0.808 | 0.594 | 0.069 | 0.215 | 0.184 |
| Hybrid | - | - | 0.088 | 0.260 | 0.227 |

## Likely questions

**Is the hybrid much better than item-based CF?** No: 0.227 against 0.221, about 3%. The difference is small but not luck. The 95% confidence interval is +0.004 to +0.009.

**Why did content-based get a weight of 0?** On the validation data, adding it lowered the score once the other two were mixed.

**Then what is content-based good for?** It can recommend a new comic that nobody has rated, and it can explain itself with tags.

**Why does the hybrid have no RMSE?** It mixes preference scores, not stars.
