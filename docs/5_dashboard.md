# Dashboard and comic shop

Files: `dashboard/app.py`, `shop/app.py`, `shop/engine.py`, `shop/characters.py`, `src/panelpicks/app_export.py`

Both apps are made with Streamlit. They only read the small files in `results`. The heavy processing was already done in Spark.

## Dashboard pages

| Page | What it shows |
|---|---|
| Overview | Size of the data and the pipeline |
| Dataset insights | Long tail, comic types, groups of readers, most-rated works |
| Model comparison | All scores, how the settings were chosen, and why the winner wins |
| Recommendation explorer | The top 10 of each model for a real reader, with the correct ones marked |
| More like this | Similar works by content and by readers |
| Performance | Time by data size, cores and file format |

## Inky's Comic Shop

A visitor picks comics they like, and the hybrid model recommends the next ones with a reason for each. Four characters show what each model would say alone: Nell (item-based CF), Tess (content-based), Max (implicit ALS) and Poppy (popularity).

The button **A real reader** loads someone from the test set and marks the recommendations that they really liked later. It works well in a live demo. Some readers get no hits, which is normal, so try a few.

## Likely questions

**How can it recommend to someone who is not in the data?** Item-based CF and content-based only need the similar works of the chosen comics. For ALS, the app keeps the factors of the works fixed and solves one small equation for the new visitor.

**Why does the app use pandas?** Only to read small finished files. The data processing is in Spark.
