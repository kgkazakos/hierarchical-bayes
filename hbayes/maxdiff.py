"""MaxDiff (best-worst scaling) — aggregate counting and hierarchical Bayes.

Two engines, mirroring the rest of the package:

* **aggregate** — the standard best-worst count score per item,
  ``(times best - times worst) / times shown``. Pure NumPy, offline,
  deterministic. It gives a population ranking and nothing else: one number per
  item, no per-respondent detail, no pooling.

* **mcmc** — a hierarchical multinomial-logit model fit with PyMC. Item
  utilities are pooled across respondents: each respondent gets their own
  utility vector, shrunk toward the population in proportion to how much (and
  how consistently) they chose. This is the estimator that yields stable
  *per-respondent* utilities — the input a segmentation actually wants — plus a
  population ranking with credible intervals. Behind the ``[mcmc]`` extra.

Done properly, MaxDiff *is* a hierarchical model; aggregate counting is the flat
approximation everyone reaches for first.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .models import ItemUtility, MaxDiffDataset, MaxDiffResult


def _require_pymc():
    try:
        import arviz as az
        import pymc as pm
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "MaxDiff hierarchical Bayes needs the optional 'mcmc' extra. "
            "Install it with: pip install hierarchical-bayes[mcmc]"
        ) from error
    return pm, az


def _count_scores(dataset: MaxDiffDataset) -> np.ndarray:
    """Best-worst count score per item, in ``[-1, 1]``."""
    n_items = dataset.n_items
    best = np.zeros(n_items)
    worst = np.zeros(n_items)
    shown = np.zeros(n_items)
    for task in dataset.tasks:
        for position, item in enumerate(task.shown):
            shown[item] += 1
            if position == task.best:
                best[item] += 1
            elif position == task.worst:
                worst[item] += 1
    shown = np.where(shown == 0, 1.0, shown)
    return (best - worst) / shown


def _ranks(values: np.ndarray) -> list[int]:
    """1-based competition-free ranks; the highest value is rank 1."""
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=int)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks.tolist()


def aggregate(dataset: MaxDiffDataset) -> MaxDiffResult:
    """Offline best-worst count analysis — a population ranking only."""
    scores = _count_scores(dataset)
    ranks = _ranks(scores)
    items = [
        ItemUtility(
            item=dataset.items[index],
            count_score=float(scores[index]),
            rank_count=int(ranks[index]),
        )
        for index in range(dataset.n_items)
    ]
    items.sort(key=lambda item: item.rank_count)
    result = MaxDiffResult(
        engine="aggregate",
        n_items=dataset.n_items,
        n_respondents=dataset.n_respondents,
        n_tasks=dataset.n_tasks,
        set_size=dataset.set_size,
        items=items,
        narration="",
    )
    result.narration = describe_maxdiff(result)
    return result


def fit_maxdiff(
    dataset: MaxDiffDataset,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 2,
    seed: int = 42,
) -> MaxDiffResult:
    """Hierarchical multinomial-logit MaxDiff via PyMC.

    Returns population utilities (zero-sum, identified) with credible intervals,
    per-respondent utilities, and convergence diagnostics.
    """
    pm, az = _require_pymc()
    n_items = dataset.n_items
    n_respondents = dataset.n_respondents

    respondent_index = np.array([task.respondent for task in dataset.tasks])
    shown = np.array([task.shown for task in dataset.tasks])  # (C, set_size)
    best_position = np.array([task.best for task in dataset.tasks])
    worst_position = np.array([task.worst for task in dataset.tasks])

    with pm.Model():
        # Population utilities, zero-sum for identification.
        mu_item = pm.ZeroSumNormal("mu_item", sigma=1.0, shape=n_items)
        # Between-respondent spread.
        tau = pm.HalfNormal("tau", sigma=1.0)
        # Non-centred respondent deviations.
        offset = pm.Normal("offset", 0.0, 1.0, shape=(n_respondents, n_items))
        utility = pm.Deterministic("utility", mu_item + offset * tau)  # (R, J)

        shown_utility = utility[respondent_index[:, None], shown]  # (C, set_size)
        pm.Categorical("best", p=pm.math.softmax(shown_utility, axis=1), observed=best_position)
        pm.Categorical("worst", p=pm.math.softmax(-shown_utility, axis=1), observed=worst_position)

        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            random_seed=seed,
            progressbar=False,
            idata_kwargs={"log_likelihood": False},
        )

    mu_draws = trace.posterior["mu_item"].stack(sample=("chain", "draw")).to_numpy()  # (J, S)
    hb_mean = mu_draws.mean(axis=1)
    ci_low = np.percentile(mu_draws, 2.5, axis=1)
    ci_high = np.percentile(mu_draws, 97.5, axis=1)

    scores = _count_scores(dataset)
    rank_count = _ranks(scores)
    rank_hb = _ranks(hb_mean)

    items = [
        ItemUtility(
            item=dataset.items[index],
            count_score=float(scores[index]),
            rank_count=int(rank_count[index]),
            hb_utility=float(hb_mean[index]),
            ci_low=float(ci_low[index]),
            ci_high=float(ci_high[index]),
            rank_hb=int(rank_hb[index]),
        )
        for index in range(n_items)
    ]
    items.sort(key=lambda item: item.rank_hb)

    utility_mean = trace.posterior["utility"].mean(dim=["chain", "draw"]).to_numpy()  # (R, J)
    respondent_utilities = [
        {
            "respondent": dataset.respondents[respondent],
            "utilities": {
                dataset.items[item]: round(float(utility_mean[respondent, item]), 4)
                for item in range(n_items)
            },
        }
        for respondent in range(n_respondents)
    ]

    result = MaxDiffResult(
        engine="mcmc",
        n_items=n_items,
        n_respondents=n_respondents,
        n_tasks=dataset.n_tasks,
        set_size=dataset.set_size,
        items=items,
        narration="",
        respondent_heterogeneity=float(trace.posterior["tau"].mean()),
        diagnostics=_diagnostics(az, trace),
        respondent_utilities=respondent_utilities,
    )
    result.narration = describe_maxdiff(result)
    return result


def _diagnostics(az, trace) -> dict[str, Any]:
    rhat = az.rhat(trace, var_names=["mu_item"])["mu_item"].to_numpy()
    ess = az.ess(trace, var_names=["mu_item"])["mu_item"].to_numpy()
    if "diverging" in trace.sample_stats:
        divergences = int(trace.sample_stats["diverging"].sum())
    else:
        divergences = 0
    max_rhat = float(np.nanmax(rhat))
    min_ess = float(np.nanmin(ess))
    return {
        "max_r_hat": round(max_rhat, 4),
        "min_ess_bulk": round(min_ess, 1),
        "divergences": divergences,
        "converged": bool(max_rhat < 1.01 and divergences == 0),
    }


def describe_maxdiff(result: MaxDiffResult) -> str:
    """Plain-language reading of a MaxDiff result."""
    top = result.items[0]
    bottom = result.items[-1]
    lines: list[str] = []

    if result.engine == "aggregate":
        lines.append(
            f"Across {result.n_respondents} respondents and {result.n_tasks} best-worst "
            f"tasks, aggregate counting puts '{top.item}' on top "
            f"(count score {top.count_score:+.2f}) and '{bottom.item}' at the bottom "
            f"({bottom.count_score:+.2f})."
        )
        lines.append(
            "This is a population ranking only — one number per item, with no "
            "per-respondent detail and no pooling. Re-run with the MCMC engine for "
            "hierarchical utilities: per-respondent estimates and credible intervals."
        )
        return " ".join(lines)

    lines.append(
        f"Hierarchical Bayes pooled {result.n_items} item utilities across "
        f"{result.n_respondents} respondents ({result.n_tasks} tasks). '{top.item}' ranks "
        f"highest (utility {top.hb_utility:+.2f}, 95% CI [{top.ci_low:+.2f}, {top.ci_high:+.2f}]); "
        f"'{bottom.item}' lowest."
    )

    moved = [item for item in result.items if item.rank_hb != item.rank_count]
    if moved:
        example = max(moved, key=lambda item: abs(item.rank_hb - item.rank_count))
        lines.append(
            f"Accounting for respondent heterogeneity reorders {len(moved)} item(s) versus "
            f"naive counting — e.g. '{example.item}' moves from rank {example.rank_count} "
            f"(count) to {example.rank_hb} (HB)."
        )
    else:
        lines.append(
            "The hierarchical ranking agrees with naive counting here, but you now also "
            "have per-respondent utilities and credible intervals that counting cannot give."
        )

    lines.append(
        f"Between-respondent spread (tau) is {result.respondent_heterogeneity:.2f}; those "
        f"per-respondent utilities are the input a segmentation actually wants."
    )

    if result.diagnostics is not None and not result.diagnostics.get("converged"):
        lines.append(
            "The sampler did not cleanly converge (check R-hat and divergences) — treat "
            "these utilities as provisional and re-run with more draws."
        )

    return " ".join(lines)
