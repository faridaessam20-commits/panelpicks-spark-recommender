# Presentation plan: who presents what

The project has six parts, one for each team member. Each part has one hard idea to master, and each person presents for about 2 to 3 minutes and answers questions about their own part. Person 2 comes back after the models for the speed tests, because the speed tests are mostly about the slowest step, item-based CF. Person 6 also opens and closes the presentation. The whole presentation takes about 15 minutes, plus the live demo and questions.

The slides and the report say Person 1 to Person 6. Write each person's name and ID in the report's member table and in the README team table.

| Person | Part | Slides | Code | Explanation and likely questions |
|---|---|---|---|---|
| 6 | Evaluation and comparison | 1, 2, 12, 15 | `evaluation.py`, `train_eval.py`, `cli.py`, `config.py` | [6_evaluation.md](6_evaluation.md) |
| 1 | Data preparation | 3, 4 | `ingest.py`, `clean.py`, `eda.py`, `split.py`, the notebook | [1_data_preparation.md](1_data_preparation.md) |
| 2 | Popularity, item-based CF and performance | 5, 6, 11 | `models/popularity.py`, `models/item_cf.py`, `models/common.py`, `scalability.py` | [2_popularity_and_item_cf.md](2_popularity_and_item_cf.md) |
| 3 | Content-based and hybrid | 7, 8 | `models/content.py`, `models/hybrid.py` | [3_content_based_and_hybrid.md](3_content_based_and_hybrid.md) |
| 4 | ALS and tuning | 9, 10 | `models/als.py`, `tuning.py` | [4_als_and_tuning.md](4_als_and_tuning.md) |
| 5 | Dashboard and comic shop | 13, 14, live demo | `dashboard/`, `shop/`, `app_export.py` | [5_dashboard.md](5_dashboard.md) |

## Order and main points

| Slide | Person | Say this | Hand over with |
|---|---|---|---|
| 1. Title | 6 | Team names; each person presents their own part | "We start with the problem." |
| 2. The problem | 6 | Too many comics; millions of ratings; Spark; our three questions | "Person 1 will show the data." |
| 3. Dataset | 1 | 7.3 M records; a rating of 0 is not a rating; editions merged; 4.13 M ratings left | |
| 4. Pipeline and split | 1 | Bronze, silver, gold Parquet; split by time, oldest 80% train, newest 20% test; same split for all models | "Person 2 will present the first two models." |
| 5. Popularity and item-based CF | 2 | Popularity is the baseline; item-based CF finds works rated alike by the same readers, using a self-join in Spark | |
| 6. Comics come in series | 2 | NDCG@10 0.221, 6 times popularity; 47% of its hits continue a series | "Person 3 will present content-based and the hybrid." |
| 7. Content-based | 3 | Reader tags, description and author; TF-IDF; NDCG@10 0.184; works for new comics | |
| 8. Hybrid | 3 | 60% item-based CF + 40% implicit ALS, chosen on validation data; 0.227, 3% better | "Person 4 will present ALS." |
| 9. ALS | 4 | Explicit ALS: best RMSE (0.779) but worst list; implicit ALS: 0.191; averages alone give 0.788 | |
| 10. Tuning | 4 | Validation data is the newest 10% of training; best implicit settings; 0.154 to 0.191 | "Person 2 will show the speed tests." |
| 11. Performance | 2 | Item-based CF is the slowest step; 4.3 times the data, 3.2 times the time; 16 cores, 6.6 times faster; Parquet 8 times faster | "Person 6 will compare all the models." |
| 12. Results | 6 | One table, same test for all; item-based CF best for lists, ALS best for stars; scores match Spark MLlib | "Person 5 will show the dashboard." |
| 13. Dashboard | 5 | Live: pick a reader, show the green frames | |
| 14. Comic shop | 5 | Live: pick comics, draw, then "A real reader" | "Person 6 will conclude." |
| 15. Conclusion | 6 | Choose the model by the task; limits; next steps | Questions: each person answers about their own part |

## Before the discussion

* Each person reads their explanation file and the code of their part, and can explain it without the slides.
* Each person should also know the main result (slide 12), because the supervisor may ask anyone.
* Person 5 opens both apps before the presentation starts, and tries "A real reader" a few times, because some readers have no correct guesses.
* Person 1 should be ready to run the quick demo of the pipeline (`python run_pipeline.py demo`, or `MODE = "demo"` in the notebook) if the supervisor asks to see it run.
