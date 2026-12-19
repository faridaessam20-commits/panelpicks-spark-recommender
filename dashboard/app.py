"""PanelPicks dashboard  -  streamlit run dashboard/app.py

Reads only the small result files written by the Spark pipeline (results/).
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("PP_RESULTS_DIR", ROOT / "results"))

st.set_page_config(page_title="PanelPicks - Comics Recommender", page_icon="📚", layout="wide")

MODEL_ORDER = ["popularity", "item_cf", "als", "content", "als_implicit", "hybrid"]
MODEL_LABEL = {"popularity": "Popularity", "item_cf": "Item-based CF",
               "als": "ALS (MF)", "content": "Content (TF-IDF)", "als_implicit": "ALS implicit (MF, ranking)",
               "hybrid": "Hybrid (CF + ALS + content)"}
MODEL_COLOR = {"Popularity": "#8D99AE", "Item-based CF": "#3A86FF",
               "ALS (MF)": "#8338EC", "Content (TF-IDF)": "#FB8500",
               "Content-based (TF-IDF)": "#FB8500", "ALS implicit (MF, ranking)": "#C77DFF",
               "Hybrid (CF + ALS + content)": "#2A9D8F"}
SEGMENT_COLOR = {"Manga & Manhwa": "#E4572E", "Superhero": "#3A86FF",
                 "Graphic novels & indie": "#2A9D8F", "Graphic non-fiction": "#8338EC",
                 "Comic strips & humour": "#FFB703"}
NO_COVER = "https://s.gr-assets.com/assets/nophoto/book/111x148-bcc042a9c91a29c1d680899eff700a03.png"

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
.kpi {background:#F4EFE6;border-radius:14px;padding:14px 16px;border-left:6px solid #E4572E}
.kpi .v {font-size:1.7rem;font-weight:800;line-height:1.1}
.kpi .l {font-size:.8rem;color:#555;text-transform:uppercase;letter-spacing:.04em}
.grid {display:flex;flex-wrap:wrap;gap:10px}
.card {width:112px;font-size:.72rem;line-height:1.15}
.card img {width:112px;height:160px;object-fit:cover;border-radius:6px;box-shadow:0 2px 6px rgba(0,0,0,.18)}
.card .t {font-weight:600;margin-top:4px;max-height:2.4em;overflow:hidden}
.card .s {color:#666}
.hit img {outline:4px solid #2A9D8F}
.badge {display:inline-block;background:#FFE8DF;color:#9C2C0C;border-radius:999px;padding:3px 10px;
        margin:2px;font-size:.78rem}
.hero {font-size:2.3rem;font-weight:900;letter-spacing:-.02em;margin-bottom:0}
.sub {color:#666;margin-top:0}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- loading
@st.cache_data
def csv(name: str) -> pd.DataFrame | None:
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def pq(name: str) -> pd.DataFrame | None:
    p = RES / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def js(name: str):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def need(df, what: str) -> bool:
    if df is None:
        st.info(f"{what} not found - run the pipeline first (`python run_pipeline.py all`).")
        return False
    return True


def kpi(col, value, label):
    col.markdown(f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div></div>",
                 unsafe_allow_html=True)


def fmt(n) -> str:
    n = float(n)
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return f"{n:,.0f}"


def cover_grid(df: pd.DataFrame, hits: set | None = None, caption_col: str | None = None):
    cards = []
    for _, r in df.iterrows():
        img = r.get("image_url") or NO_COVER
        if "nophoto" in str(img):
            img = NO_COVER
        cls = "card hit" if hits and r["item_idx"] in hits else "card"
        sub = html.escape(str(r.get(caption_col, ""))) if caption_col else html.escape(str(r.get("author_name") or ""))
        cards.append(
            f"<div class='{cls}'><a href='{r.get('url') or '#'}' target='_blank'>"
            f"<img src='{img}'/></a><div class='t'>{html.escape(str(r['title']))}</div>"
            f"<div class='s'>{sub}</div></div>")
    st.markdown(f"<div class='grid'>{''.join(cards)}</div>", unsafe_allow_html=True)


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", legend_title_text="")
    return fig


# ----------------------------------------------------------------------------- sidebar
st.sidebar.markdown("## 📚 PanelPicks")
st.sidebar.caption("Comics, manga & graphic-novel recommendations with Apache Spark")
page = st.sidebar.radio("Go to", ["Overview", "Dataset insights", "Model comparison",
                                  "Recommendation explorer", "More like this", "Performance"])
run = js("pipeline_run.json") or {}
if run:
    st.sidebar.caption(f"Spark {run.get('spark_version', '?')} · master `{run.get('master', '?')}`")

summary = js("eda/summary.json")
items = pq("dashboard/items.parquet")
comparison = csv("model_comparison.csv")

# ============================================================================= OVERVIEW
if page == "Overview":
    st.markdown("<p class='hero'>PanelPicks</p>", unsafe_allow_html=True)
    st.markdown("<p class='sub'>Which comic should you read next? Four recommenders - popularity, "
                "item-based collaborative filtering, ALS matrix factorisation and TF-IDF 'Shelf DNA' - "
                "and a hybrid of them, trained with Spark on millions of Goodreads comic & manga interactions.</p>",
                unsafe_allow_html=True)
    if need(summary, "EDA summary"):
        c = st.columns(6)
        kpi(c[0], fmt(summary["raw_interactions"]), "raw interactions")
        kpi(c[1], fmt(summary["ratings"]), "clean ratings")
        kpi(c[2], fmt(summary["users"]), "readers")
        kpi(c[3], fmt(summary["works"]), "works (comics)")
        kpi(c[4], fmt(summary["editions_collapsed"]), "editions merged")
        kpi(c[5], f"{summary['density_pct']:.3f}%", "matrix density")

    st.subheader("Pipeline")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#F4EFE6", color="#E4572E", fontname="Helvetica"];
  raw [label="Raw JSON.gz\\n7.3M interactions\\n89K editions", fillcolor="#FFE8DF"];
  bronze [label="Bronze Parquet\\ntyped, repartitioned"];
  silver [label="Silver Parquet\\neditions→works · k-core\\nsegments · shelf tokens"];
  gold [label="Gold Parquet\\ntemporal 80/20 split\\nfixed eval users"];
  m1 [label="Popularity"]; m2 [label="Item-CF"]; m3 [label="ALS"]; m4 [label="Content TF-IDF"];
  m5 [label="Hybrid (extra)"];
  ev [label="Same metrics\\nRMSE · MAE · P/R/NDCG@10", fillcolor="#FFE8DF"];
  dash [label="Streamlit\\ndashboard", fillcolor="#FFE8DF"];
  raw -> bronze -> silver -> gold; gold -> m1; gold -> m2; gold -> m3; gold -> m4;
  m1 -> ev; m2 -> ev; m3 -> ev; m4 -> ev; m2 -> m5; m3 -> m5; m4 -> m5; m5 -> ev; ev -> dash;
}""")

    c1, c2 = st.columns(2)
    kinds = csv("eda/interaction_kinds.csv")
    if kinds is not None:
        fig = px.pie(kinds, names="kind", values="count", hole=.55, title="What readers do on Goodreads",
                     color_discrete_sequence=["#E4572E", "#FFB703", "#8D99AE"])
        c1.plotly_chart(style(fig), width="stretch")
    rd = csv("eda/rating_distribution.csv")
    if rd is not None:
        fig = px.bar(rd, x="rating", y="count", title="Rating distribution (clean data)",
                     color_discrete_sequence=["#E4572E"])
        c2.plotly_chart(style(fig), width="stretch")
    if comparison is not None:
        best = comparison.sort_values("NDCG@10", ascending=False).iloc[0]
        st.success(f"**Best top-10 recommender: {best['model']}** - NDCG@10 = {best['NDCG@10']:.4f}, "
                   f"Recall@10 = {best['Recall@10']:.4f}. See *Model comparison* for the full table.")

# ============================================================================= DATASET
elif page == "Dataset insights":
    st.header("Dataset insights")
    st.caption("Goodreads Comics & Graphic Novels (UCSD Book Graph, Wan & McAuley 2018)")
    c1, c2 = st.columns(2)
    lt = csv("eda/long_tail.csv")
    if lt is not None:
        fig = px.area(lt, x="item_pct", y="ratings_pct", title="Long tail: % of ratings vs % of works",
                      labels={"item_pct": "% of works (most rated first)", "ratings_pct": "% of all ratings"},
                      color_discrete_sequence=["#E4572E"])
        c1.plotly_chart(style(fig), width="stretch")
        top10 = lt.iloc[(lt["item_pct"] - 10).abs().argsort()[:1]]["ratings_pct"].values[0]
        c1.caption(f"The top 10% of works receive **{top10:.0f}%** of all ratings.")
    ua = csv("eda/user_activity.csv")
    ip = csv("eda/item_popularity.csv")
    if ua is not None and ip is not None:
        both = pd.concat([ua.assign(kind="ratings per reader"), ip.assign(kind="ratings per work")])
        fig = px.bar(both, x="bucket", y="count", color="kind", barmode="group",
                     title="Heavy-tailed activity", color_discrete_sequence=["#3A86FF", "#FFB703"])
        c2.plotly_chart(style(fig), width="stretch")

    st.subheader("Comic traditions (segments voted by reader shelves)")
    seg = csv("eda/segments.csv")
    c1, c2 = st.columns([1.1, 1])
    if seg is not None:
        fig = px.bar(seg, x="ratings", y="segment", orientation="h", color="segment",
                     color_discrete_map=SEGMENT_COLOR, title="Ratings per segment",
                     hover_data=["works", "mean_rating", "five_star_share"])
        c1.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
    srd = csv("eda/segment_rating_distribution.csv")
    if srd is not None:
        srd["share"] = srd["count"] / srd.groupby("segment")["count"].transform("sum")
        fig = px.bar(srd, x="segment", y="share", color="rating", title="How each tradition is rated",
                     color_continuous_scale="OrRd")
        c2.plotly_chart(style(fig), width="stretch")
    tribes = csv("eda/reader_tribes.csv")
    if tribes is not None and summary:
        c1, c2 = st.columns([1.1, 1])
        fig = px.bar(tribes, x="dominant_segment", y="users", color="dominant_segment",
                     color_discrete_map=SEGMENT_COLOR, title="Reader tribes: each reader's dominant tradition",
                     hover_data=["avg_loyalty", "avg_segments_read"])
        c1.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
        c2.markdown("#### Cross-over readers")
        c2.metric("Readers who rated manga", f"{100 * summary['share_users_read_manga']:.1f}%")
        c2.metric("Readers who rated superhero comics", f"{100 * summary['share_users_read_superhero']:.1f}%")
        c2.metric("Readers who rated both", f"{100 * summary['share_users_read_both']:.1f}%")

    c1, c2 = st.columns(2)
    sh = csv("eda/top_shelves.csv")
    if sh is not None:
        fig = px.bar(sh.head(25).iloc[::-1], x="readers", y="shelf", orientation="h",
                     title="Top content shelves (reader-written tags)", color_discrete_sequence=["#2A9D8F"])
        c1.plotly_chart(style(fig, 560), width="stretch")
    ay = csv("eda/activity_by_year.csv")
    py_ = csv("eda/publication_years.csv")
    if ay is not None:
        fig = px.bar(ay, x="year", y="ratings", title="Ratings per year", color_discrete_sequence=["#8338EC"])
        c2.plotly_chart(style(fig, 270), width="stretch")
    if py_ is not None:
        fig = px.line(py_, x="publication_year", y="count", title="Works by publication year",
                      color_discrete_sequence=["#E4572E"])
        c2.plotly_chart(style(fig, 270), width="stretch")

    st.subheader("Most rated works")
    mr = csv("eda/most_rated.csv")
    if mr is not None:
        cover_grid(mr.head(16))
    st.subheader("Best rated works (≥ 200 ratings)")
    br = csv("eda/best_rated.csv")
    if br is not None:
        br["cap"] = br["mean_rating"].map(lambda x: f"★ {x:.2f}")
        cover_grid(br.head(16), caption_col="cap")

# ============================================================================= MODELS
elif page == "Model comparison":
    st.header("Model comparison")
    st.caption("Same temporal 80/20 split, same evaluation users, same metrics. Relevant = test rating ≥ 4, K = 10.")
    if need(comparison, "Model comparison"):
        cols = ["model", "RMSE", "MAE", "Precision@10", "Recall@10", "NDCG@10", "HitRate@10",
                "Coverage@10", "Novelty@10", "filled_with_popular_pct", "total_seconds"]
        show = comparison[[c for c in cols if c in comparison.columns]].copy()
        better_low = {"RMSE", "MAE", "total_seconds", "filled_with_popular_pct"}
        st.dataframe(
            show.style.format({c: "{:.4f}" for c in show.columns if c not in ("model",)})
            .highlight_max(subset=[c for c in show.columns if c not in better_low | {"model"}], color="#C8F2E6")
            .highlight_min(subset=[c for c in show.columns if c in better_low], color="#C8F2E6"),
            width="stretch", hide_index=True)

        long = comparison.melt(id_vars="model", value_vars=["Precision@10", "Recall@10", "NDCG@10"],
                               var_name="metric", value_name="value")
        c1, c2 = st.columns([1.4, 1])
        fig = px.bar(long, x="metric", y="value", color="model", barmode="group",
                     color_discrete_map=MODEL_COLOR, title="Top-10 ranking quality")
        c1.plotly_chart(style(fig), width="stretch")
        err = comparison.melt(id_vars="model", value_vars=["RMSE", "MAE"], var_name="metric", value_name="value")
        fig = px.bar(err, x="metric", y="value", color="model", barmode="group",
                     color_discrete_map=MODEL_COLOR, title="Rating-prediction error (lower is better)")
        c2.plotly_chart(style(fig), width="stretch")

        c1, c2 = st.columns(2)
        fig = px.scatter(comparison, x="Coverage@10", y="NDCG@10", size="Novelty@10", color="model",
                         color_discrete_map=MODEL_COLOR, title="Accuracy vs catalogue coverage (bubble = novelty)",
                         size_max=40)
        c1.plotly_chart(style(fig), width="stretch")
        fig = px.bar(comparison, x="model", y=["fit_seconds", "predict_seconds", "recommend_seconds"],
                     title="Time per model (s)", color_discrete_sequence=["#E4572E", "#FFB703", "#2A9D8F"])
        c2.plotly_chart(style(fig), width="stretch")

        full = js("model_comparison.json") or []
        params = {r["model_key"]: r.get("params") for r in full}
        tuning = js("tuning.json")
        if tuning:
            st.subheader("How the settings were chosen")
            st.caption("Validation = the newest 10% of each reader's *train* ratings. The test set was not used.")
            c1, c2, c3 = st.columns(3)
            c1.markdown("**Explicit ALS** (lowest RMSE wins)")
            c1.dataframe(pd.DataFrame(tuning["als"]).sort_values("val_RMSE"), hide_index=True, width="stretch")
            c2.markdown("**Implicit ALS** (highest NDCG@10 wins)")
            c2.dataframe(pd.DataFrame(tuning["als_implicit"]).sort_values("val_NDCG@10", ascending=False),
                         hide_index=True, width="stretch")
            c3.markdown("**Hybrid weights** (best 8)")
            c3.dataframe(pd.DataFrame(tuning["hybrid"]).sort_values("val_NDCG@10", ascending=False).head(8),
                         hide_index=True, width="stretch")
        if params.get("hybrid"):
            w = params["hybrid"]
            st.markdown("**Hybrid score** = " + " + ".join(f"{w[k]:.0%} {MODEL_LABEL[k]}" for k in w if w[k] > 0))
        checks = csv("metric_check.csv")
        if checks is not None:
            gap = (checks["ours"] - checks["mllib"]).abs().max()
            st.caption(f"Our Precision, Recall and NDCG code was checked against Spark MLlib's RankingEvaluator: "
                       f"{len(checks)} scores, largest difference {gap:.1e}.")

        insights = csv("model_insights.csv")
        if insights is not None:
            st.subheader("What kind of comics does each model recommend?")
            show = insights.drop(columns=["model_key"]).rename(columns={
                "median_ratings_of_recommended": "Median ratings of a recommended work",
                "share_top50_popular": "In the 50 most loved", "share_continues_series": "Continues a started series",
                "hits": "Hits", "share_of_hits_continuing_series": "Hits that continue a series"})
            st.dataframe(show.style.format({c: "{:.1%}" for c in show.columns if c not in (
                "model", "Hits", "Median ratings of a recommended work")}, na_rep="-"), hide_index=True, width="stretch")

        st.subheader("Why does the winner win?")
        best_rank = comparison.sort_values("NDCG@10", ascending=False).iloc[0]["model"]
        best_rmse = comparison.sort_values("RMSE").iloc[0]["model"]
        st.markdown(f"* **Best ranking (NDCG@10): {best_rank}.  Best rating prediction (RMSE): {best_rmse}.**")
        expl_path = ROOT / "docs" / "results_discussion.md"
        if expl_path.exists():
            st.markdown(expl_path.read_text(encoding="utf-8"))

# ============================================================================= EXPLORER
elif page == "Recommendation explorer":
    st.header("Recommendation explorer")
    recs, train, test = pq("dashboard/demo_recs.parquet"), pq("dashboard/demo_train.parquet"), pq("dashboard/demo_test.parquet")
    dna = pq("dashboard/demo_shelf_dna.parquet")
    if need(recs, "Demo recommendations") and items is not None:
        meta = items.set_index("item_idx")
        users = sorted(recs["user_idx"].unique())
        sizes = train.groupby("user_idx").size()
        uid = st.selectbox("Pick a reader", users,
                           format_func=lambda u: f"Reader #{u}  ·  {sizes.get(u, 0)} rated works")
        hist = train[train.user_idx == uid].merge(items, on="item_idx").sort_values(["rating", "ts"], ascending=False)
        fut = test[test.user_idx == uid]
        liked_future = set(fut[fut.rating >= 4].item_idx)

        seg_mix = hist["segment"].value_counts(normalize=True)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown("##### Shelf DNA (top terms of the content profile)")
            row = dna[dna.user_idx == uid] if dna is not None else pd.DataFrame()
            if len(row):
                chips = "".join(f"<span class='badge'>{html.escape(t.replace('shelf_', '#').replace('author_', '✍ author '))}</span>"
                                for t in row.iloc[0]["terms"])
                st.markdown(chips, unsafe_allow_html=True)
        with c2:
            fig = px.pie(values=seg_mix.values, names=seg_mix.index, hole=.6, color=seg_mix.index,
                         color_discrete_map=SEGMENT_COLOR)
            fig.update_traces(textposition="inside", textinfo="percent")
            st.plotly_chart(style(fig, 190).update_layout(showlegend=False, margin=dict(t=0, b=0)),
                            width="stretch")

        st.markdown(f"##### What this reader rated highest (train) - {len(hist)} works")
        hist["cap"] = hist["rating"].map(lambda r: "★" * int(r))
        cover_grid(hist.head(12), caption_col="cap")

        st.markdown(f"##### Top-10 from each model  ·  green frame = the reader really rated it ≥ 4 later "
                    f"({len(liked_future)} such works in their test period)")
        for key in MODEL_ORDER:
            r = recs[(recs.user_idx == uid) & (recs.model == key)].sort_values("rank").merge(items, on="item_idx")
            n_hit = int(r.item_idx.isin(liked_future).sum())
            st.markdown(f"**{MODEL_LABEL[key]}** - {n_hit} hit(s)")
            cover_grid(r, hits=liked_future, caption_col="segment")

# ============================================================================= MORE LIKE THIS
elif page == "More like this":
    st.header("More like this")
    sims = pq("dashboard/similar_items.parquet")
    if need(sims, "Similar items") and items is not None:
        anchors = items[items.item_idx.isin(sims.item_idx.unique())].sort_values("n_ratings", ascending=False)
        labels = {r.item_idx: f"{r.title}  -  {r.author_name}" for r in anchors.itertuples()}
        pick = st.selectbox("Choose a comic", list(labels), format_func=lambda i: labels[i])
        a = items[items.item_idx == pick].iloc[0]
        c1, c2 = st.columns([1, 5])
        c1.image(a["image_url"] if isinstance(a["image_url"], str) and "nophoto" not in a["image_url"] else NO_COVER, width=120)
        c2.markdown(f"### {a['title']}\n{a['author_name']} · {a['segment']} · "
                    f"{int(a['publication_year']) if pd.notna(a['publication_year']) else '?'} · "
                    f"★ {a['mean_rating']:.2f} from {int(a['n_ratings']):,} ratings")
        for key, title in [("content", "Content-based: similar *shelves, story & creator*"),
                           ("item_cf", "Item-CF: *readers who loved it also loved*")]:
            s = sims[(sims.item_idx == pick) & (sims.model == key)].sort_values("rank")
            s = s.merge(items, left_on="nbr_idx", right_on="item_idx", suffixes=("_a", ""))
            s["cap"] = s["sim"].map(lambda x: f"sim {x:.2f}")
            st.markdown(f"##### {title}")
            if len(s):
                cover_grid(s, caption_col="cap")
            else:
                st.caption("No neighbours with enough co-raters.")

# ============================================================================= PERFORMANCE
elif page == "Performance":
    st.header("Performance & scalability")
    note = js("scalability_note.json")
    if note:
        st.caption(note["note"])
    stg = csv("scalability_storage.csv")
    if stg is not None:
        c1, c2 = st.columns(2)
        fig = px.bar(stg, x="format", y="seconds", title="Scan + aggregation time: raw JSON.gz vs Parquet",
                     color="format", color_discrete_sequence=["#8D99AE", "#E4572E"], text="seconds")
        c1.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
        fig = px.bar(stg, x="format", y="size_mb", title="Size on disk (MB)", color="format",
                     color_discrete_sequence=["#8D99AE", "#E4572E"], text="size_mb")
        c2.plotly_chart(style(fig).update_layout(showlegend=False), width="stretch")
    sc = csv("scalability_data_size.csv")
    if sc is not None:
        st.subheader("Processing time vs data size")
        cols = [c for c in sc.columns if c.endswith("_total_seconds")] + ["clean_seconds", "split_seconds"]
        long = sc.melt(id_vars=["ratings"], value_vars=cols, var_name="stage", value_name="seconds")
        long["stage"] = long["stage"].str.replace("_total_seconds", "").str.replace("_seconds", "")
        fig = px.line(long, x="ratings", y="seconds", color="stage", markers=True,
                      title="Wall-clock time per stage (25 / 50 / 75 / 100 % of readers)")
        st.plotly_chart(style(fig, 420), width="stretch")
        ndcg_cols = [c for c in sc.columns if c.endswith("_NDCG@10")]
        if ndcg_cols:
            long = sc.melt(id_vars=["ratings"], value_vars=ndcg_cols, var_name="model", value_name="NDCG@10")
            long["model"] = long["model"].str.replace("_NDCG@10", "").map(MODEL_LABEL)
            fig = px.line(long, x="ratings", y="NDCG@10", color="model", markers=True,
                          color_discrete_map=MODEL_COLOR, title="Does more data help? NDCG@10 vs data size")
            st.plotly_chart(style(fig), width="stretch")
        st.dataframe(sc, hide_index=True, width="stretch")
    cores = csv("scalability_cores.csv")
    if cores is not None and len(cores):
        c1, c2 = st.columns(2)
        show = cores.assign(cores=cores["cores"].astype(str))
        fig = px.bar(show, x="cores", y="als_fit_seconds", text="als_fit_seconds", title="ALS training time (s) by number of cores",
                     labels={"als_fit_seconds": "seconds"}, color_discrete_sequence=["#8338EC"])
        c1.plotly_chart(style(fig), width="stretch")
        fig = px.line(show, x="cores", y="speedup", markers=True, text=show["speedup"].map("{:.1f}x".format),
                      title="Speed-up compared with 1 core", color_discrete_sequence=["#E4572E"])
        c2.plotly_chart(style(fig.update_traces(textposition="top center")), width="stretch")
    if run.get("timings_by_stage"):
        t = pd.DataFrame(list(run["timings_by_stage"].items()), columns=["stage", "seconds"])
        fig = px.bar(t, x="seconds", y="stage", orientation="h", title="Last full pipeline run - time per step",
                     color_discrete_sequence=["#2A9D8F"])
        st.plotly_chart(style(fig, 520), width="stretch")
