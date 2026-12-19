"""Inky's Comic Shop - a playful front-end for the PanelPicks recommenders.

    streamlit run shop/app.py --server.port 8502

Inky (a living ink bottle) asks which comics you loved, then *draws* your next
reads as a comic page. Four advisors - one per model - give their own picks and
explain their reasoning in their own voice.
"""
from __future__ import annotations

import html
import random
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from characters import ADVISORS, CSS as CHAR_CSS, INKY, inky  # noqa: E402
from engine import RES, Engine  # noqa: E402

st.set_page_config(page_title="Inky's Comic Shop", page_icon="🖋️", layout="wide")

NO_COVER = "https://s.gr-assets.com/assets/nophoto/book/111x148-bcc042a9c91a29c1d680899eff700a03.png"
PANEL_COLORS = ["#FFF3C4", "#DDEBFF", "#FFE1E8", "#E3F7EC", "#EFE3FF", "#FFE8D1"]

st.markdown(CHAR_CSS + """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bangers&family=Comic+Neue:wght@400;700&display=swap');
.stApp {background-color:#FFF8E7;
  background-image: radial-gradient(#F2D9A6 1.2px, transparent 1.2px); background-size: 14px 14px;}
.block-container {padding-top: 1.2rem; max-width: 1250px;}
h1,h2,h3,.bangers {font-family: 'Bangers', Impact, sans-serif !important; letter-spacing: 1.5px;}
.banner {text-align:center; margin: 0 0 6px 0;}
.banner .t {display:inline-block; font-family:'Bangers',Impact,sans-serif; font-size:64px; color:#FFD23F;
  -webkit-text-stroke: 3px #1d1d1f; text-shadow: 5px 5px 0 #E4572E; transform: rotate(-2deg); letter-spacing:3px}
.banner .s {font-family:'Comic Neue',sans-serif; font-weight:700; font-size:18px; color:#333}
.bubble {position:relative; background:#fff; border:4px solid #1d1d1f; border-radius:26px; padding:18px 22px;
  font-family:'Comic Neue',sans-serif; font-size:21px; font-weight:700; color:#1d1d1f; box-shadow:6px 6px 0 #1d1d1f;
  animation: pop .35s ease-out both;}
.bubble:before {content:""; position:absolute; left:-30px; top:42px; border:15px solid transparent;
  border-right:26px solid #1d1d1f;}
.bubble:after {content:""; position:absolute; left:-19px; top:46px; border:11px solid transparent;
  border-right:20px solid #fff;}
.bubble small {display:block; font-weight:400; font-size:15px; color:#555; margin-top:6px}
.step {font-family:'Bangers',Impact,sans-serif; font-size:30px; letter-spacing:2px; color:#1d1d1f;
  background:#FFD23F; display:inline-block; padding:2px 14px; border:3px solid #1d1d1f; box-shadow:4px 4px 0 #1d1d1f;
  transform:rotate(-1deg); margin:18px 0 10px 0}
.page {background:#fff; border:6px solid #1d1d1f; box-shadow:10px 10px 0 #1d1d1f; padding:14px;
  display:grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap:14px;}
.panel {position:relative; border:4px solid #1d1d1f; padding:10px 10px 12px 10px; min-height:330px;
  animation: pop .5s cubic-bezier(.2,1.4,.4,1) both; overflow:hidden}
.panel .cap {background:#FFD23F; border:3px solid #1d1d1f; font-family:'Comic Neue',sans-serif; font-weight:700;
  font-size:13px; text-transform:uppercase; padding:4px 34px 4px 8px; margin:-2px -2px 10px -2px; line-height:1.2}
.panel img {display:block; margin:0 auto; height:180px; max-width:100%; object-fit:cover; border:3px solid #1d1d1f;
  box-shadow:4px 4px 0 rgba(0,0,0,.25); transform:rotate(-1.5deg)}
.panel .tt {font-family:'Comic Neue',sans-serif; font-weight:700; font-size:15px; margin-top:10px; line-height:1.2}
.panel .au {font-family:'Comic Neue',sans-serif; font-size:13px; color:#555}
.panel .num {position:absolute; right:14px; top:10px; font-family:'Bangers',Impact; font-size:26px; color:#E4572E;
  -webkit-text-stroke:1px #1d1d1f}
.stamp {position:absolute; right:-6px; bottom:22px; background:#2A9D8F; color:#fff; border:3px solid #1d1d1f;
  font-family:'Bangers',Impact; font-size:17px; letter-spacing:1px; padding:3px 10px; transform:rotate(-12deg);
  box-shadow:3px 3px 0 #1d1d1f}
.pow {position:absolute; right:6px; top:62px; font-family:'Bangers',Impact; font-size:20px; color:#fff;
  background:#E4572E; border:3px solid #1d1d1f; padding:2px 10px; transform:rotate(6deg)}
.splash {display:inline-block; background:#24304F; color:#fff; font-family:'Comic Neue',sans-serif; font-weight:700;
  padding:6px 14px; margin:4px; border-radius: 48% 52% 45% 55% / 55% 45% 55% 45%; border:2px solid #1d1d1f;
  animation: pop .4s both}
.adv {background:#fff; margin-bottom:14px; border:4px solid #1d1d1f; box-shadow:6px 6px 0 #1d1d1f; padding:12px; height:100%;
  font-family:'Comic Neue',sans-serif;}
.adv .nm {font-family:'Bangers',Impact; font-size:28px; letter-spacing:1.5px; line-height:1}
.adv .rl {font-size:14px; color:#444; margin-bottom:6px}
.adv .tag {display:inline-block; font-size:12px; font-weight:700; border:2px solid #1d1d1f; border-radius:999px;
  padding:1px 8px; margin:2px 0 8px 0}
.adv .say {background:#F7F3EA; border:2px dashed #1d1d1f; border-radius:12px; padding:8px 10px; font-size:14px;
  font-weight:700; margin-bottom:8px}
.mini {display:flex; gap:8px; align-items:center; margin:6px 0; font-size:13px; line-height:1.15}
.mini img {width:38px; height:54px; object-fit:cover; border:2px solid #1d1d1f}
.mini .why {color:#666; font-size:11.5px}
.trophy {font-size:13px; font-weight:700; color:#9C2C0C}
.league {font-family:'Comic Neue',sans-serif; font-weight:700}
.bar {height:26px; border:3px solid #1d1d1f; margin:4px 0 10px 0; display:flex; align-items:center; padding-left:8px;
  font-family:'Bangers',Impact; letter-spacing:1px; color:#1d1d1f; box-shadow:3px 3px 0 #1d1d1f}
@keyframes pop {from {transform: scale(.6) rotate(-4deg); opacity:0} to {transform: none; opacity:1}}
div.stButton > button {font-family:'Bangers',Impact,sans-serif; letter-spacing:1.5px; font-size:20px;
  border:3px solid #1d1d1f; box-shadow:4px 4px 0 #1d1d1f; border-radius:10px}
div.stButton > button:hover {transform: translate(-1px,-1px); box-shadow:6px 6px 0 #1d1d1f}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Inky is unpacking the shop...")
def load_engine() -> Engine:
    return Engine()


@st.cache_data
def load_readers():
    tr = pd.read_parquet(RES / "dashboard" / "demo_train.parquet")
    te = pd.read_parquet(RES / "dashboard" / "demo_test.parquet")
    return tr, te


@st.cache_data
def load_scores() -> dict:
    p = RES / "model_comparison.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p).set_index("model_key")["NDCG@10"].to_dict()
    return {"popularity": d.get("popularity"), "item_cf": d.get("item_cf"),
            "als": d.get("als_implicit"), "content": d.get("content"), "hybrid": d.get("hybrid")}


try:
    eng = load_engine()
except FileNotFoundError:
    st.error("The shop is closed: model files are missing. Run `python run_pipeline.py train app` first.")
    st.stop()

items = eng.items
ss = st.session_state
ss.setdefault("picks", {})          # item_idx -> stars
ss.setdefault("drawn", False)
ss.setdefault("future", set())      # for real readers: works they loved later (test set)
ss.setdefault("reader", None)


def cover(i: int) -> str:
    url = items.at[i, "image_url"] if i in items.index else None
    return url if isinstance(url, str) and "nophoto" not in url else NO_COVER


def short(t: str, n: int = 60) -> str:
    t = str(t)
    return t if len(t) <= n else t[: n - 1] + "…"


def set_picks(picks: dict, reader=None, future=None):
    ss.picks = picks
    ss.reader = reader
    ss.future = future or set()
    ss.drawn = False


PRESETS = {
    "🍥 Manga fan": ["Death Note, Vol. 1", "Fullmetal Alchemist, Vol. 1", "Naruto, Vol. 01", "Fruits Basket, Vol. 1"],
    "🦸 Superhero fan": ["Batman: The Killing Joke", "Batman: Year One", "Watchmen", "Kingdom Come"],
    "🎨 Indie & memoir": ["Persepolis: The Story of a Childhood", "Maus I", "Fun Home", "Blankets"],
}

# ----------------------------------------------------------------------------- banner + scene
st.markdown("<div class='banner'><span class='t'>INKY'S COMIC SHOP</span><br>"
            "<span class='s'>Tell Inky what you loved — Inky will draw your next reads! "
            "(powered by Spark recommenders)</span></div>", unsafe_allow_html=True)

picks = ss.picks
if not picks:
    mood, line, small = "happy", "Hi, I'm Inky! 🖋️ I've read every comic in this shop.", \
        "Tell me 3 or more comics you loved, or pick a quick start below, and I'll draw you a page of what to read next."
elif not ss.drawn:
    names = ", ".join(short(items.at[p, "title"], 28) for p in list(picks)[:3])
    mood, line, small = "wow", f"Ooh, {names}{'…' if len(picks) > 3 else ''}! Great taste.", \
        "Adjust the stars if you like, then press the big button and watch me draw."
else:
    mood, line, small = "drawing", "Ta-daa! Here's your page — fresh from my pen.", \
        "Scroll down to see why I picked each one, and what my four advisor friends think."

scene_l, scene_r = st.columns([1, 3.2], vertical_alignment="center")
scene_slot = scene_l.empty()
bubble_slot = scene_r.empty()
scene_slot.markdown(inky(mood), unsafe_allow_html=True)
bubble_slot.markdown(f"<div class='bubble'>{html.escape(line)}<small>{html.escape(small)}</small></div>",
                     unsafe_allow_html=True)

# ----------------------------------------------------------------------------- step 1: your shelf
st.markdown("<div class='step'>STEP 1 · YOUR SHELF</div>", unsafe_allow_html=True)
qs = st.columns(4)
for col, (label, titles) in zip(qs, PRESETS.items()):
    if col.button(label, width="stretch"):
        found = [eng.find(t) for t in titles]
        set_picks({i: 5.0 for i in found if i is not None})
        st.rerun()
if qs[3].button("🎲 A real reader", width="stretch",
                help="Load a real Goodreads reader from the test set: their favourites become the picks, "
                     "and Inky's page shows what they REALLY read later."):
    tr, te = load_readers()
    uid = random.choice(sorted(tr.user_idx.unique()))
    h = tr[tr.user_idx == uid].sort_values(["rating", "ts"], ascending=False).head(6)
    fut = set(te[(te.user_idx == uid) & (te.rating >= 4)].item_idx)
    set_picks({int(r.item_idx): float(r.rating) for r in h.itertuples() if r.item_idx in items.index},
              reader=int(uid), future=fut)
    st.rerun()

popular_ids = list(eng.popular[:8000])
options = list(dict.fromkeys(list(ss.picks) + popular_ids))
chosen = st.multiselect(
    "Search the shop (8,000 most-read comics) and add the ones you loved:", options=options,
    default=list(ss.picks),
    format_func=lambda i: f"{short(items.at[i, 'title'], 70)} — {items.at[i, 'author_name']}",
    placeholder="Type a title, e.g. Saga, One Piece, Sandman, Hellboy…")
if set(chosen) != set(ss.picks):
    ss.picks = {i: ss.picks.get(i, 5.0) for i in chosen}
    ss.drawn = False
    ss.future, ss.reader = (ss.future, ss.reader) if set(chosen) <= set(ss.future) | set(ss.picks) else (set(), None)
    st.rerun()

if ss.picks:
    if ss.reader is not None:
        st.caption(f"🎲 Real reader #{ss.reader} from the test set — {len(ss.future)} comics they loved *later* "
                   "are hidden from Inky. Let's see if Inky can guess them!")
    cols = st.columns(min(6, len(ss.picks)))
    for n, i in enumerate(list(ss.picks)):
        with cols[n % len(cols)]:
            st.image(cover(i), width=86)
            ss.picks[i] = float(st.select_slider(short(items.at[i, "title"], 34), options=[1, 2, 3, 4, 5],
                                                 value=int(ss.picks[i]), key=f"stars_{i}",
                                                 format_func=lambda v: "★" * v))

    st.markdown("<div class='step'>STEP 2 · LET INKY DRAW</div>", unsafe_allow_html=True)
    go = st.button("🖋️  INKY, DRAW MY NEXT READS!", type="primary", width="stretch")
    if go:
        dl, dr = st.columns([1, 3.2], vertical_alignment="center")
        dl.markdown(inky("thinking", 150), unsafe_allow_html=True)
        talk = dr.empty()
        for msg in ["Hmm… let me look at your shelf…", "Asking my advisor friends…", "Sharpening my quill… ✍️"]:
            talk.markdown(f"<div class='bubble'>{msg}</div>", unsafe_allow_html=True)
            time.sleep(0.8)
        ss.drawn = True
        st.rerun()

# ----------------------------------------------------------------------------- the comic page
if ss.picks and ss.drawn:
    p = dict(ss.picks)
    main = eng.recommend("hybrid", p, k=6)
    source = "the hybrid model: " + " + ".join(
        f"{eng.weights[k]:.0%} {who}" for k, who in (("item_cf", "Nell's co-reading map"),
        ("als_implicit", "Max's taste factors"), ("content", "Tess's shelf tags")) if eng.weights[k] > 0)
    st.markdown("<div class='step'>YOUR NEXT-READS PAGE</div>", unsafe_allow_html=True)
    panels = []
    for n, r in enumerate(main):
        if r.next_in_series:
            cap = "📖 Next in a series you started!"
        elif r.because is not None and r.because in items.index:
            cap = f"Because you loved {short(items.at[r.because, 'title'], 42)}"
        else:
            cap = "Inky's hunch!"
        stamp = "<div class='stamp'>✓ They read it later!</div>" if r.item_idx in ss.future else ""
        pow_ = "<div class='pow'>POW!</div>" if n == 0 else ""
        panels.append(
            f"<div class='panel' style='background:{PANEL_COLORS[n % 6]};animation-delay:{n * .12:.2f}s'>"
            f"<div class='cap'>{html.escape(cap)}</div><div class='num'>{n + 1}</div>"
            f"<a href='{items.at[r.item_idx, 'url']}' target='_blank'><img src='{cover(r.item_idx)}'/></a>"
            f"<div class='tt'>{html.escape(short(items.at[r.item_idx, 'title'], 70))}</div>"
            f"<div class='au'>{html.escape(str(items.at[r.item_idx, 'author_name']))} · "
            f"{html.escape(str(items.at[r.item_idx, 'segment']))}</div>{stamp}{pow_}</div>")
    st.markdown(f"<div class='page'>{''.join(panels)}</div>", unsafe_allow_html=True)
    hits = sum(r.item_idx in ss.future for r in main)
    st.caption(f"Drawn with {source}." + (f"  **{hits} of 6** panels are comics this reader really loved later!"
                                           if ss.reader is not None else ""))

    dna = eng.shelf_dna(p)
    if dna:
        st.markdown("<div class='step'>YOUR SHELF DNA</div>", unsafe_allow_html=True)
        st.markdown("".join(f"<span class='splash' style='animation-delay:{k * .06:.2f}s'>#{html.escape(t)}</span>"
                            for k, t in enumerate(dna)), unsafe_allow_html=True)
        st.caption("The reader-written shelves that appear most on the comics you loved (weighted by your stars).")

    # ------------------------------------------------------------------------- advisors
    st.markdown("<div class='step'>ASK THE ADVISORS</div>", unsafe_allow_html=True)
    st.caption("Each friend of Inky is one of the four recommendation models, trained with Spark on 4.1 M ratings.")
    scores = load_scores()
    best = max((k for k in scores if scores[k] is not None and k != "hybrid"), key=lambda k: scores[k], default=None)
    acols = st.columns(4)
    for col, key in zip(acols, ["item_cf", "content", "als", "popularity"]):
        a = ADVISORS[key]
        recs = eng.recommend(key, p, k=5)
        rows = []
        for r in recs:
            why = "next in your series" if r.next_in_series else (
                f"like {short(items.at[r.because, 'title'], 26)}" if r.because in items.index else
                f"{int(items.at[r.item_idx, 'n_ratings']):,} readers")
            star = " ✓" if r.item_idx in ss.future else ""
            rows.append(f"<div class='mini'><img src='{cover(r.item_idx)}'/><div><b>"
                        f"{html.escape(short(items.at[r.item_idx, 'title'], 46))}{star}</b>"
                        f"<div class='why'>{html.escape(why)}</div></div></div>")
        score = scores.get(key)
        trophy = "<div class='trophy'>🏆 best advisor in our evaluation</div>" if key == best else ""
        col.markdown(
            f"<div class='adv' style='border-top:12px solid {a['color']}'>{a['draw'](110)}"
            f"<div class='nm' style='color:{a['color']}'>{a['name']}</div><div class='rl'>{a['role']}</div>"
            f"<span class='tag' style='background:{a['color']}22'>{a['model']}"
            f"{f' · NDCG@10 {score:.3f}' if score else ''}</span>{trophy}"
            f"<div class='say'>“{html.escape(a['line'])}”</div>{''.join(rows) or '<i>Nothing to say yet…</i>'}</div>",
            unsafe_allow_html=True)

    if scores:
        st.markdown("<div class='step'>THE ADVISOR LEAGUE</div>", unsafe_allow_html=True)
        st.caption("Who guesses best what 5,000 real readers read next? (NDCG@10 on the held-out future, "
                   "same split for everyone)")
        top = max(v for v in scores.values() if v)
        bars = []
        for key in sorted(scores, key=lambda k: -(scores[k] or 0)):
            a = ADVISORS.get(key) or INKY
            v = scores[key] or 0
            bars.append(f"<div class='league'>{a['name']} <span style='color:#666;font-weight:400'>"
                        f"({a['model']})</span></div><div class='bar' style='width:{max(8, 100 * v / top):.0f}%;"
                        f"background:{a['color']}'>{v:.3f}</div>")
        st.markdown("".join(bars), unsafe_allow_html=True)

st.markdown("<br><center style='font-family:Comic Neue,sans-serif;color:#777'>PanelPicks · AID 411 Big Data · "
            "models trained with Apache Spark on the Goodreads Comics & Graphic Novels dataset</center>",
            unsafe_allow_html=True)
