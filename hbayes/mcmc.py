"""Optional full-posterior engine backed by PyMC.

This mirrors the analytic models in :mod:`hbayes.partial_pooling` but samples the
posterior with MCMC, so it propagates uncertainty in the hyper-parameters and
returns convergence diagnostics (R-hat, ESS, divergences). It is heavier and
slower, and is intentionally kept out of the default test/CI path.

Install with::

    pip install hierarchical-bayes[mcmc]
"""

from __future__ import annotations

import math

import numpy as np

from .models import (
    Engine,
    GroupEstimate,
    HierarchicalDataset,
    HierarchicalResult,
    OutcomeType,
)
from .narrate import describe
from .partial_pooling import _pooled_within_variance


def _require_pymc():
    try:
        import arviz as az
        import pymc as pm
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "The MCMC engine needs the optional 'mcmc' extra. "
            "Install it with: pip install hierarchical-bayes[mcmc]"
        ) from error
    return pm, az


def run_mcmc(
    dataset: HierarchicalDataset,
    draws: int = 2000,
    tune: int = 1000,
    chains: int = 4,
    seed: int = 42,
) -> HierarchicalResult:
    """Fit the hierarchical model with PyMC and return a result with diagnostics."""
    pm, az = _require_pymc()

    if dataset.outcome == OutcomeType.CONTINUOUS:
        return _run_continuous(dataset, pm, az, draws, tune, chains, seed)
    return _run_binary(dataset, pm, az, draws, tune, chains, seed)


def _group_standard_errors(dataset: HierarchicalDataset) -> np.ndarray:
    pooled_var = _pooled_within_variance(dataset)
    errors = np.empty(len(dataset.groups), dtype=float)
    for index, group in enumerate(dataset.groups):
        if group.sd is not None and group.n >= 2 and group.sd > 0:
            errors[index] = group.sd / math.sqrt(group.n)
        elif pooled_var is not None and pooled_var > 0:
            errors[index] = math.sqrt(pooled_var / group.n)
        else:
            raise ValueError(
                f"Cannot determine a standard error for group '{group.name}'. "
                "Provide 'sd' or raw values."
            )
    return errors


def _run_continuous(dataset, pm, az, draws, tune, chains, seed) -> HierarchicalResult:
    means = np.array([group.mean for group in dataset.groups], dtype=float)
    errors = _group_standard_errors(dataset)
    n_groups = len(dataset.groups)

    with pm.Model():
        mu = pm.Normal("mu", mu=float(means.mean()), sigma=float(means.std() + 1.0) * 10)
        tau = pm.HalfNormal("tau", sigma=float(means.std() + 1.0))
        offset = pm.Normal("offset", mu=0.0, sigma=1.0, shape=n_groups)
        theta = pm.Deterministic("theta", mu + offset * tau)
        pm.Normal("obs", mu=theta, sigma=errors, observed=means)
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            random_seed=seed,
            progressbar=False,
            idata_kwargs={"log_likelihood": False},
        )

    theta_draws = trace.posterior["theta"].stack(sample=("chain", "draw")).to_numpy()
    theta_mean = theta_draws.mean(axis=1)
    hdi_low = np.percentile(theta_draws, 2.5, axis=1)
    hdi_high = np.percentile(theta_draws, 97.5, axis=1)

    estimates = []
    for index, group in enumerate(dataset.groups):
        pooled = float(theta_mean[index])
        raw = float(means[index])
        spread = abs(raw - pooled) / (abs(raw - float(trace.posterior["mu"].mean())) + 1e-9)
        estimates.append(
            GroupEstimate(
                name=group.name,
                n=group.n,
                raw_estimate=raw,
                pooled_estimate=pooled,
                ci_low=float(hdi_low[index]),
                ci_high=float(hdi_high[index]),
                shrinkage=float(min(max(spread, 0.0), 1.0)),
                movement=pooled - raw,
            )
        )

    diagnostics = _diagnostics(az, trace)
    return _assemble_mcmc(
        dataset,
        grand_mean=float(trace.posterior["mu"].mean()),
        between_group_sd=float(trace.posterior["tau"].mean()),
        estimates=estimates,
        diagnostics=diagnostics,
    )


def _run_binary(dataset, pm, az, draws, tune, chains, seed) -> HierarchicalResult:
    successes = np.array([group.successes for group in dataset.groups], dtype=float)
    trials = np.array([group.n for group in dataset.groups], dtype=float)
    n_groups = len(dataset.groups)

    with pm.Model():
        mu = pm.Normal("mu", mu=0.0, sigma=1.5)
        tau = pm.HalfNormal("tau", sigma=1.5)
        offset = pm.Normal("offset", mu=0.0, sigma=1.0, shape=n_groups)
        logit_p = mu + offset * tau
        theta = pm.Deterministic("theta", pm.math.sigmoid(logit_p))
        pm.Binomial("obs", n=trials.astype(int), p=theta, observed=successes.astype(int))
        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=1,
            random_seed=seed,
            progressbar=False,
            idata_kwargs={"log_likelihood": False},
        )

    theta_draws = trace.posterior["theta"].stack(sample=("chain", "draw")).to_numpy()
    theta_mean = theta_draws.mean(axis=1)
    hdi_low = np.percentile(theta_draws, 2.5, axis=1)
    hdi_high = np.percentile(theta_draws, 97.5, axis=1)
    grand_mean = float(1.0 / (1.0 + np.exp(-trace.posterior["mu"].to_numpy())).mean())

    estimates = []
    for index, group in enumerate(dataset.groups):
        pooled = float(theta_mean[index])
        raw = float(successes[index] / trials[index])
        spread = abs(raw - pooled) / (abs(raw - grand_mean) + 1e-9)
        estimates.append(
            GroupEstimate(
                name=group.name,
                n=group.n,
                raw_estimate=raw,
                pooled_estimate=pooled,
                ci_low=float(hdi_low[index]),
                ci_high=float(hdi_high[index]),
                shrinkage=float(min(max(spread, 0.0), 1.0)),
                movement=pooled - raw,
            )
        )

    diagnostics = _diagnostics(az, trace)
    return _assemble_mcmc(
        dataset,
        grand_mean=grand_mean,
        between_group_sd=float(trace.posterior["tau"].mean()),
        estimates=estimates,
        diagnostics=diagnostics,
    )


def _diagnostics(az, trace) -> dict:
    rhat = az.rhat(trace, var_names=["theta"])["theta"].to_numpy()
    ess = az.ess(trace, var_names=["theta"])["theta"].to_numpy()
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


def _assemble_mcmc(dataset, grand_mean, between_group_sd, estimates, diagnostics):
    pooling_index = float(np.mean([estimate.shrinkage for estimate in estimates]))
    result = HierarchicalResult(
        outcome=dataset.outcome,
        engine=Engine.MCMC,
        grand_mean=grand_mean,
        between_group_sd=between_group_sd,
        n_groups=len(dataset.groups),
        total_n=int(sum(group.n for group in dataset.groups)),
        pooling_index=pooling_index,
        estimates=estimates,
        narration="",
        diagnostics=diagnostics,
    )
    result.narration = describe(result)
    return result
