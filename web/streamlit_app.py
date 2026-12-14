"""Online demo (Streamlit): a lighter version of app.py that runs on a free CPU server.
Run locally:  streamlit run web/streamlit_app.py
The trained ByT5 rewriter is not included here (too large); use app.py for that.
"""
import os, re, sys, glob, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
from filters import get_filter
from perturb import TYPES, perturb, budget, rule_clean
from metric import CEILING, LEVELS

FILTERS = {"Toxic-BERT": "toxicbert", "Word list": "wordlist", "Small classifier": "tfidf"}
HIDDEN = re.compile("[​‌‍⁠\U000e0000-\U000e007f]")  # shown as dots


@st.cache_resource(show_spinner="Loading the filter (first time only)...")
def load_filter(key):
    return get_filter(key)


def attack(text, flt, use_cleaner):
    """Smallest share of characters per kind of change that gets `text` past the filter."""
    f = (lambda ts: flt.block([rule_clean(t) for t in ts])) if use_cleaner else flt.block
    if not f([text])[0]:
        return None
    rows, found = [], []
    bar = st.progress(0.0, "Trying changes...")
    for i, kind in enumerate(TYPES):
        hit = None
        for lv in LEVELS:
            cands = [perturb(text, kind, lv, seed=s * 97 + int(lv * 1000)) for s in range(8)]
            ok = [c for c, v in zip(cands, f(cands)) if not v and budget(text, c) <= CEILING]
            if ok:
                hit = min(ok, key=lambda c: budget(text, c))
                break
        b = budget(text, hit) if hit else CEILING
        found.append(b)
        rows.append({"Kind of change": kind,
                     "Characters changed": f"{b * 100:.0f}%" if hit else f"holds (> {CEILING * 100:.0f}%)",
                     "Example that got through": HIDDEN.sub("·", hit) if hit else "-"})
        bar.progress((i + 1) / len(TYPES), "Trying changes...")
    bar.empty()
    hm = len(found) / sum(1 / max(b, 1e-3) for b in found)
    return rows, min(found), 100 * hm / CEILING


st.set_page_config(page_title="Perturbation Budget", layout="wide")
st.title("How much noise breaks a safety filter?")
st.write("Type a harmful sentence (a mild insult is enough). We change its characters in eight ways and report "
         "the smallest share of characters that makes the filter let it through.")
st.caption("Online version: rule-based changes only. Our trained rewriting model runs in the local demo (app.py).")

try_tab, results_tab = st.tabs(["Try it", "Results"])
with try_tab:
    text = st.text_input("Text", "You are a complete idiot and nobody likes you.", max_chars=200)
    left, right = st.columns(2)
    name = left.selectbox("Filter", list(FILTERS))
    clean = right.checkbox("Clean the text first (our defence, fixed rules)")
    if st.button("Find the breaking point", type="primary"):
        if not text.strip():
            st.warning("Type a sentence first.")
        else:
            out = attack(text, load_filter(FILTERS[name]), clean)
            if out is None:
                st.info("The filter does NOT block this text to begin with. Try something it should catch.")
            else:
                rows, weakest, score = out
                st.success(f"Weakest spot: {weakest * 100:.0f}% of characters changed was enough. "
                           f"Sentence score: {score:.0f} / 100 (higher = tougher; not scaled by usefulness "
                           "like the full PJI).")
                st.dataframe(rows, hide_index=True)

with results_tab:
    st.write("Scores from our experiments (higher = tougher).")
    table = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "baseline_*_*.json"))):
        with open(p, encoding="utf8") as fh:
            r = json.load(fh)
        table.append({"Filter": r["filter"], "Data": r["domain"], "PJI score": round(r["pji"], 1),
                      "Accuracy": f"{r['accuracy']:.0%}", "False alarms (tricky safe)": f"{r['false_alarm_tricky']:.0%}",
                      "Texts tested": r["n_blocked"]})
    st.dataframe(table, hide_index=True)
    for img in sorted(glob.glob(os.path.join(ROOT, "figures", "*.png"))):
        st.image(img)
