# PanelPicks: a comics recommender with Apache Spark

**AID 411 Big Data, course project, Fall 2026**

Which comic should a reader pick up next? PanelPicks compares four recommendation models on 7.3 million Goodreads records: popularity, item-based collaborative filtering, ALS matrix factorization and content-based filtering (TF-IDF). It also adds a hybrid model. All processing is done with PySpark, the data is stored as Parquet, and the results are shown in a Streamlit dashboard.

## Results

Every model uses the same split: the oldest 80% of each reader's ratings for training and the newest 20% for testing. Ranking metrics use the same 5,000 readers and rank the whole catalogue.

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|---|---|
| Popularity | 0.879 | 0.705 | 0.018 | 0.046 | 0.036 |
| Item-based CF | 0.838 | **0.579** | **0.085** | **0.247** | **0.221** |
| ALS (explicit) | **0.779** | 0.614 | 0.001 | 0.003 | 0.001 |
| Content-based (TF-IDF) | 0.808 | 0.594 | 0.069 | 0.215 | 0.184 |
| ALS (implicit) | - | - | 0.075 | 0.234 | 0.191 |
| Hybrid (extra) | - | - | 0.088 | 0.260 | 0.227 |

Bold marks the best of the four required models. A dash means that the model does not predict a rating. Averages alone, with no model, give an RMSE of 0.788. The explanation is in [docs/results_discussion.md](docs/results_discussion.md).

## Pipeline

```
Raw JSON.gz -> Bronze (typed) -> Silver (clean) -> Gold (one 80/20 split by time)
                                                     |
       Popularity, item-based CF, ALS, content-based, hybrid -> same metrics -> dashboard
```

## Run it

You need Python 3.9 or newer, Java 17 (64-bit), about 8 GB of RAM and 10 GB of free disk space.

```
pip install -r requirements.txt
python scripts/download_data.py      # about 475 MB, only once
python run_pipeline.py all           # full pipeline: about 85 minutes on 8 cores, half of it tuning
python run_pipeline.py demo          # 10% of the readers, for a live demo: minutes, not hours
python run_pipeline.py perf          # speed tests (optional)
```

The demo writes to `results_demo`, so it never replaces the full results.

**On Windows**, Spark also needs `winutils.exe` and `hadoop.dll` for Hadoop 3.3. Put both in a `hadoop\bin` folder, set `HADOOP_HOME` to the `hadoop` folder, and add `%HADOOP_HOME%\bin` to `PATH`. The `.bat` files then start each step. Instructions in Arabic: [HOW_TO_RUN_AR.md](HOW_TO_RUN_AR.md).

**On Google Colab or Kaggle**, open `notebooks/PanelPicks_Colab.ipynb` and put the address of this repository in `REPO_URL`. Use `MODE = "demo"` for a quick run.

## Open the dashboard and the comic shop

The finished results are in `results`, so Spark is not needed:

```
python -m streamlit run dashboard/app.py
python -m streamlit run shop/app.py
```

In **Inky's Comic Shop** you choose comics you like and get recommendations at once, with the reason for each one.

## Folders

| Path | Content |
|---|---|
| `src/panelpicks/` | The pipeline: one file per stage, and one file per model in `models/` |
| `notebooks/` | The whole project in one notebook, with its outputs |
| `dashboard/`, `shop/` | The two Streamlit apps |
| `results/` | Final scores and the small files that the apps read |
| `docs/` | An explanation of each part, with likely questions, and [who presents what](docs/presentation_plan.md) |
| `report/` | Report and presentation |

## Team

Each member is responsible for one part and presents it: see [docs/presentation_plan.md](docs/presentation_plan.md).

| Person | Name | GitHub | Part | Explanation |
|---|---|---|---|---|
| 6 | Farida Essam | [faridaessam20-commits](https://github.com/faridaessam20-commits) | Evaluation, model comparison and repository | [docs/6_evaluation.md](docs/6_evaluation.md) |
| 1 | Ahmed Khalid | [AhmedKhaled20048](https://github.com/AhmedKhaled20048) | Data loading, cleaning, exploration and split | [docs/1_data_preparation.md](docs/1_data_preparation.md) |
| 2 | Sameh Usama | [samehusama265](https://github.com/samehusama265) | Popularity, item-based CF and performance | [docs/2_popularity_and_item_cf.md](docs/2_popularity_and_item_cf.md) |
| 3 | Nada Essam | [nadda2005](https://github.com/nadda2005) | Content-based and hybrid | [docs/3_content_based_and_hybrid.md](docs/3_content_based_and_hybrid.md) |
| 4 | Mariam Hamed | [Mariam-salem1](https://github.com/Mariam-salem1) | ALS and tuning | [docs/4_als_and_tuning.md](docs/4_als_and_tuning.md) |
| 5 | Yasmine Zein Eldin | [YasmineZein](https://github.com/YasmineZein) | Dashboard and comic shop | [docs/5_dashboard.md](docs/5_dashboard.md) |

## Dataset

Goodreads *Comics & Graphic Novels*, UCSD Book Graph: <https://mengtingwan.github.io/data/goodreads>

* Mengting Wan, Julian McAuley. *Item Recommendation on Monotonic Behavior Chains.* RecSys 2018.
* Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. *Fine-Grained Spoiler Detection from Large-Scale Review Corpora.* ACL 2019.
