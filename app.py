"""Streamlit explorer for hierarchical-bayes MaxDiff.

Upload best-worst responses (or use the bundled sample), get a population ranking
from aggregate counting, and — with the ``[mcmc]`` extra installed — a full
hierarchical fit: per-respondent utilities, credible intervals, and a
respondent-by-item heatmap.

Run with::

    pip install hierarchical-bayes[ui]   # also install [mcmc] for the HB engine
    streamlit run app.py
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from hbayes import aggregate, load_maxdiff
from hbayes.maxdiff import fit_maxdiff

HAS_PYMC = importlib.util.find_spec("pymc") is not None
HAS_DSPY = importlib.util.find_spec("dspy") is not None

st.set_page_config(page_title="hierarchical-bayes · MaxDiff", layout="wide")

FONT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=DM+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, label {
    font-family: 'DM Sans', sans-serif;
}
code, pre, .stCode, [data-testid="stMetricValue"] {
    font-family: 'DM Mono', monospace;
}
h1, h2, h3 { font-family: 'DM Sans', sans-serif; font-weight: 700; letter-spacing: -0.01em; }
.app-mono { font-family: 'DM Mono', monospace; color: #6b7280; }

.cpr-brand { display: flex; align-items: center; gap: 10px; margin: 2px 0 14px; }
.cpr-mark {
    font-family: 'DM Mono', monospace; font-weight: 500; font-size: 13px; color: #ffffff;
    background: #185FA5; border-radius: 7px; padding: 6px 9px; letter-spacing: 0.04em;
}
.cpr-name {
    font-family: 'DM Sans', sans-serif; font-weight: 700; font-size: 13px;
    color: #1f2937; line-height: 1.15;
}
.cpr-tag { font-family: 'DM Mono', monospace; font-size: 10px; color: #6b7280; margin-top: 2px; }
.cpr-tool {
    font-family: 'DM Mono', monospace; font-weight: 500; font-size: 15px;
    color: #185FA5; margin-top: 4px;
}
.cpr-tool-desc { font-family: 'DM Sans', sans-serif; font-size: 11px; color: #6b7280; margin-bottom: 6px; }
.cpr-steps { margin: 2px 0 6px 0; padding-left: 18px; }
.cpr-steps li {
    font-family: 'DM Sans', sans-serif; font-size: 11.5px; color: #374151;
    margin-bottom: 4px; line-height: 1.3;
}
.cpr-list { font-family: 'DM Sans', sans-serif; font-size: 11.5px; color: #374151; line-height: 1.5; }
.cpr-dim { color: #9ca3af; font-size: 10.5px; }
</style>
"""
st.markdown(FONT_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# sample data — a small, deterministic best-worst study with a known ranking
# --------------------------------------------------------------------------- #
def _sample_long_df(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    items = ["Price", "Integrations", "Speed", "Design", "Support"]
    true_util = np.array([1.2, 0.3, 0.0, -0.5, -0.9])
    n_respondents, n_tasks, set_size = 10, 6, 4
    n_items = len(items)
    rows: list[dict] = []
    for respondent in range(n_respondents):
        resp_util = true_util + rng.normal(0.0, 0.3, n_items)
        for task in range(n_tasks):
            shown = rng.choice(n_items, size=set_size, replace=False)
            perturbed = resp_util[shown] + rng.gumbel(size=set_size)
            best_local = int(np.argmax(perturbed))
            worst_local = int(np.argmin(perturbed))
            for position, item in enumerate(shown):
                rows.append(
                    {
                        "respondent": f"R{respondent + 1:02d}",
                        "task": task + 1,
                        "item": items[item],
                        "best": int(position == best_local),
                        "worst": int(position == worst_local),
                    }
                )
    return pd.DataFrame(rows)


def _dataset_from_df(df: pd.DataFrame):
    tmp = Path(tempfile.mkdtemp()) / "maxdiff.csv"
    df.to_csv(tmp, index=False)
    return load_maxdiff(tmp)


def _items_frame(result) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "item": item.item,
                "count_score": item.count_score,
                "rank_count": item.rank_count,
                "hb_utility": item.hb_utility,
                "ci_low": item.ci_low,
                "ci_high": item.ci_high,
                "rank_hb": item.rank_hb,
            }
            for item in result.items
        ]
    )


# --------------------------------------------------------------------------- #
# sidebar — inputs
# --------------------------------------------------------------------------- #
st.title("hierarchical-bayes · MaxDiff explorer")
st.markdown(
    "<div class='app-mono'>best-worst scaling with partial pooling — "
    "aggregate counting, or hierarchical utilities per respondent</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        "<div class='cpr-brand'><div class='cpr-mark'>CPR</div>"
        "<div><div class='cpr-name'>Computational<br>Product Research</div>"
        "<div class='cpr-tag'>Orbital Series · S5</div></div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='cpr-tool'>hierarchical-bayes</div>"
        "<div class='cpr-tool-desc'>partial pooling for noisy per-group estimates</div>",
        unsafe_allow_html=True,
    )

    st.markdown("**How it works**")
    st.markdown(
        "<ol class='cpr-steps'>"
        "<li>Load best-worst responses, or use the sample</li>"
        "<li>Pick an engine — aggregate or hierarchical</li>"
        "<li>Run → ranking + per-respondent utilities</li>"
        "</ol>",
        unsafe_allow_html=True,
    )

    st.markdown("**What it supports**")
    st.markdown(
        "<div class='cpr-list'>"
        "<b>Partial pooling</b> — continuous · binary<br>"
        "<b>MaxDiff</b> — aggregate · hierarchical<br>"
        "<span class='cpr-dim'>engines: analytic (offline) · PyMC · LLM (optional)</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.header("Data")
    source = st.radio("Input", ["Sample data", "Upload CSV"], index=0)
    uploaded = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Long-format CSV: respondent, task, item, best, worst", type=["csv"]
        )

    st.header("Engine")
    engine_labels = ["Aggregate (offline)"]
    if HAS_PYMC:
        engine_labels.append("Hierarchical Bayes")
    engine = st.radio("Method", engine_labels, index=0)
    if not HAS_PYMC:
        st.caption(
            "Hierarchical engine needs the optional extra: "
            "`pip install hierarchical-bayes[mcmc]`"
        )

    draws, tune = 1000, 1000
    if engine == "Hierarchical Bayes":
        draws = st.slider("Draws per chain", 200, 2000, 1000, step=100)
        tune = st.slider("Tuning steps", 200, 2000, 1000, step=100)

    st.header("Narration")
    backend = ""
    if HAS_DSPY:
        backend = st.text_input(
            "LLM backend (optional)", value="", placeholder="anthropic/claude-sonnet-4-6"
        ).strip()
    else:
        st.caption("Install an LLM extra (e.g. `[anthropic]`) for richer narration.")

    run = st.button("Run analysis", type="primary")


# --------------------------------------------------------------------------- #
# resolve the input frame
# --------------------------------------------------------------------------- #
df: pd.DataFrame | None = None
if source == "Sample data":
    df = _sample_long_df()
elif uploaded is not None:
    df = pd.read_csv(uploaded)

if df is None:
    st.info("Upload a long-format best-worst CSV, or switch to the sample data.")
    st.stop()

with st.expander("Input preview", expanded=False):
    st.dataframe(df.head(24), use_container_width=True)


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
if not run:
    st.caption("Set your options in the sidebar, then **Run analysis**.")
    st.stop()

try:
    dataset = _dataset_from_df(df)
except ValueError as error:
    st.error(f"Could not read that as MaxDiff data: {error}")
    st.stop()

if engine == "Hierarchical Bayes":
    with st.spinner("Sampling the hierarchical model — this can take a moment…"):
        result = fit_maxdiff(dataset, draws=draws, tune=tune)
else:
    result = aggregate(dataset)

if backend:
    from hbayes.llm import enrich

    try:
        with st.spinner("Asking the LLM for a reading…"):
            result.llm_narration = enrich(result, backend)
    except Exception as error:  # noqa: BLE001 - surface any backend/credential error
        st.warning(f"LLM narration unavailable: {error}")

is_hb = result.engine == "mcmc"
items_df = _items_frame(result)


# --------------------------------------------------------------------------- #
# headline metrics
# --------------------------------------------------------------------------- #
cols = st.columns(5 if is_hb else 4)
cols[0].metric("Items", result.n_items)
cols[1].metric("Respondents", result.n_respondents)
cols[2].metric("Tasks", result.n_tasks)
cols[3].metric("Set size", result.set_size)
if is_hb and result.respondent_heterogeneity is not None:
    cols[4].metric("Spread (tau)", f"{result.respondent_heterogeneity:.2f}")


# --------------------------------------------------------------------------- #
# ranking
# --------------------------------------------------------------------------- #
st.subheader("Population ranking")

if is_hb:
    order = items_df.sort_values("rank_hb")["item"].tolist()
    base = alt.Chart(items_df).encode(
        y=alt.Y("item:N", sort=order, title=None),
    )
    bars = base.mark_point(filled=True, size=110, color="#185FA5").encode(
        x=alt.X("hb_utility:Q", title="HB utility (zero-sum)"),
        tooltip=["item", "hb_utility", "ci_low", "ci_high", "rank_hb", "count_score"],
    )
    intervals = base.mark_rule(color="#185FA5", strokeWidth=2).encode(
        x="ci_low:Q", x2="ci_high:Q"
    )
    st.altair_chart((intervals + bars).properties(height=40 * len(order)), use_container_width=True)
    table = items_df.sort_values("rank_hb")[
        ["rank_hb", "item", "hb_utility", "ci_low", "ci_high", "count_score", "rank_count"]
    ].rename(
        columns={
            "rank_hb": "rank",
            "hb_utility": "HB utility",
            "ci_low": "CI low",
            "ci_high": "CI high",
            "count_score": "count score",
            "rank_count": "count rank",
        }
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
else:
    order = items_df.sort_values("rank_count")["item"].tolist()
    chart = (
        alt.Chart(items_df)
        .mark_bar(color="#185FA5")
        .encode(
            y=alt.Y("item:N", sort=order, title=None),
            x=alt.X("count_score:Q", title="best-worst count score"),
            tooltip=["item", "count_score", "rank_count"],
        )
        .properties(height=40 * len(order))
    )
    st.altair_chart(chart, use_container_width=True)
    table = items_df.sort_values("rank_count")[["rank_count", "item", "count_score"]].rename(
        columns={"rank_count": "rank", "count_score": "count score"}
    )
    st.dataframe(table, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# per-respondent heatmap (HB only)
# --------------------------------------------------------------------------- #
if is_hb and result.respondent_utilities:
    st.subheader("Per-respondent utilities")
    st.markdown(
        "<div class='app-mono'>the input a segmentation actually wants — "
        "model estimates shrunk toward the population, not raw measurements</div>",
        unsafe_allow_html=True,
    )
    heat_rows = [
        {"respondent": entry["respondent"], "item": item, "utility": value}
        for entry in result.respondent_utilities
        for item, value in entry["utilities"].items()
    ]
    heat_df = pd.DataFrame(heat_rows)
    item_order = items_df.sort_values("rank_hb")["item"].tolist()
    heatmap = (
        alt.Chart(heat_df)
        .mark_rect()
        .encode(
            x=alt.X("item:N", sort=item_order, title=None),
            y=alt.Y("respondent:N", title=None),
            color=alt.Color(
                "utility:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                title="utility",
            ),
            tooltip=["respondent", "item", "utility"],
        )
        .properties(height=28 * result.n_respondents)
    )
    st.altair_chart(heatmap, use_container_width=True)


# --------------------------------------------------------------------------- #
# narration + diagnostics
# --------------------------------------------------------------------------- #
st.subheader("Reading")
st.write(result.narration)

if result.llm_narration:
    st.markdown("**LLM reading**")
    st.write(result.llm_narration)

if is_hb and result.diagnostics:
    diag = result.diagnostics
    converged = diag.get("converged")
    label = "converged" if converged else "did not cleanly converge — treat as provisional"
    with st.expander(f"MCMC diagnostics — {label}", expanded=not converged):
        dcols = st.columns(3)
        dcols[0].metric("max R-hat", f"{diag.get('max_r_hat'):.4f}")
        dcols[1].metric("min ESS", f"{diag.get('min_ess_bulk'):.0f}")
        dcols[2].metric("divergences", diag.get("divergences"))

st.caption(
    "Aggregate counting gives a population ranking only. The hierarchical engine "
    "adds per-respondent utilities and credible intervals — ranges for your "
    "judgement, not verdicts."
)
