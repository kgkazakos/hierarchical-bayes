"""Analytic empirical-Bayes partial pooling — the offline core.

No MCMC, no API calls, deterministic. Two models:

* **Continuous** — a Normal-Normal random-effects model. Between-group variance
  ``tau^2`` is estimated with the DerSimonian-Laird method of moments (the same
  closed-form estimator used in random-effects meta-analysis); each group mean
  is then a precision-weighted blend of its own data and the grand mean.

* **Binary** — a Beta-Binomial model. The Beta prior is fit by empirical Bayes
  (maximum marginal likelihood); each group rate becomes a posterior mean that
  shrinks toward the population rate as the group gets smaller.

The heavier ``mcmc`` engine (optional extra) fits the same models with full
posterior sampling and convergence diagnostics. This analytic core is an
approximation: it conditions on the point estimates of the hyper-parameters and
therefore understates uncertainty slightly. It is fast, exact in form, and
right for triage.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.stats import beta as beta_dist
from scipy.stats import betabinom

from .models import (
    Engine,
    GroupEstimate,
    HierarchicalDataset,
    HierarchicalResult,
    OutcomeType,
)
from .narrate import describe

# 97.5th percentile of the standard normal, for symmetric 95% intervals.
_Z = 1.959963984540054


def fit(dataset: HierarchicalDataset) -> HierarchicalResult:
    """Fit the analytic partial-pooling model appropriate to the outcome type."""
    if dataset.outcome == OutcomeType.CONTINUOUS:
        return _fit_continuous(dataset)
    return _fit_binary(dataset)


def _pooled_within_variance(dataset: HierarchicalDataset) -> float | None:
    numerator = 0.0
    denominator = 0.0
    for group in dataset.groups:
        if group.sd is not None and group.n >= 2:
            numerator += (group.n - 1) * group.sd**2
            denominator += group.n - 1
    if denominator <= 0:
        return None
    return numerator / denominator


def _fit_continuous(dataset: HierarchicalDataset) -> HierarchicalResult:
    groups = dataset.groups
    means = np.array([group.mean for group in groups], dtype=float)
    pooled_var = _pooled_within_variance(dataset)

    sampling_var = np.empty(len(groups), dtype=float)
    for index, group in enumerate(groups):
        if group.mean is None:
            raise ValueError(f"Group '{group.name}' is missing a mean.")
        if group.sd is not None and group.n >= 2 and group.sd > 0:
            sampling_var[index] = group.sd**2 / group.n
        elif pooled_var is not None and pooled_var > 0:
            sampling_var[index] = pooled_var / group.n
        else:
            raise ValueError(
                f"Cannot determine the sampling variance for group '{group.name}'. "
                "Provide an 'sd', supply raw values, or include groups with n>=2 so a "
                "pooled within-group variance can be estimated."
            )

    weights = 1.0 / sampling_var
    weighted_mean = float(np.sum(weights * means) / np.sum(weights))
    cochran_q = float(np.sum(weights * (means - weighted_mean) ** 2))
    n_groups = len(groups)
    moment_constant = float(np.sum(weights) - np.sum(weights**2) / np.sum(weights))
    tau2 = max(0.0, (cochran_q - (n_groups - 1)) / moment_constant) if moment_constant > 0 else 0.0

    re_weights = 1.0 / (sampling_var + tau2)
    grand_mean = float(np.sum(re_weights * means) / np.sum(re_weights))

    data_weight = tau2 / (tau2 + sampling_var)  # weight kept on the group's own data
    pooled = grand_mean + data_weight * (means - grand_mean)
    posterior_var = data_weight * sampling_var
    half_width = _Z * np.sqrt(posterior_var)

    estimates = [
        GroupEstimate(
            name=group.name,
            n=group.n,
            raw_estimate=float(means[index]),
            pooled_estimate=float(pooled[index]),
            ci_low=float(pooled[index] - half_width[index]),
            ci_high=float(pooled[index] + half_width[index]),
            shrinkage=float(1.0 - data_weight[index]),
            movement=float(pooled[index] - means[index]),
        )
        for index, group in enumerate(groups)
    ]

    return _assemble(
        dataset=dataset,
        grand_mean=grand_mean,
        between_group_sd=math.sqrt(tau2),
        estimates=estimates,
    )


def _fit_beta_binomial(
    successes: np.ndarray,
    trials: np.ndarray,
    concentration_cap: float = 1e6,
) -> tuple[float, float]:
    """Empirical-Bayes fit of the Beta prior by maximum marginal likelihood.

    When the between-group spread does not exceed binomial sampling noise, the
    marginal likelihood is maximised as the concentration (alpha + beta) runs to
    infinity — the complete-pooling limit. That is a legitimate finding ("these
    groups do not differ beyond noise"), but the raw parameter value is then
    meaningless and numerically unstable, so we cap the concentration. At the
    cap, ``between_group_sd`` reports as ~0 and every group pools fully toward
    the grand mean. The optional MCMC engine, which integrates over the
    hyper-parameters instead of plugging in a point estimate, is the better tool
    when you need calibrated uncertainty in this regime.
    """
    proportions = successes / np.where(trials == 0, 1, trials)
    if np.sum(trials) > 0:
        prior_mean = float(np.average(proportions, weights=trials))
    else:
        prior_mean = float(np.mean(proportions))
    prior_mean = min(max(prior_mean, 1e-3), 1 - 1e-3)
    spread = float(np.var(proportions)) if len(proportions) > 1 else 0.0

    if 0.0 < spread < prior_mean * (1 - prior_mean):
        concentration = max(prior_mean * (1 - prior_mean) / spread - 1.0, 1.0)
    else:
        concentration = 10.0
    alpha0 = prior_mean * concentration
    beta0 = (1 - prior_mean) * concentration

    def negative_log_likelihood(log_params: np.ndarray) -> float:
        alpha = math.exp(log_params[0])
        beta = math.exp(log_params[1])
        if alpha + beta > concentration_cap:
            return 1e12
        return -float(np.sum(betabinom.logpmf(successes, trials, alpha, beta)))

    optimised = minimize(
        negative_log_likelihood,
        x0=np.array([math.log(alpha0), math.log(beta0)]),
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 5000},
    )
    alpha = math.exp(optimised.x[0])
    beta = math.exp(optimised.x[1])
    return alpha, beta


def _fit_binary(dataset: HierarchicalDataset) -> HierarchicalResult:
    groups = dataset.groups
    for group in groups:
        if group.successes is None:
            raise ValueError(f"Group '{group.name}' is missing a 'successes' count.")
        if group.successes < 0 or group.successes > group.n:
            raise ValueError(
                f"Group '{group.name}' has successes={group.successes} outside [0, n={group.n}]."
            )

    successes = np.array([group.successes for group in groups], dtype=float)
    trials = np.array([group.n for group in groups], dtype=float)
    alpha, beta = _fit_beta_binomial(successes.astype(int), trials.astype(int))
    concentration = alpha + beta
    grand_mean = alpha / concentration

    estimates = []
    for index, group in enumerate(groups):
        alpha_post = successes[index] + alpha
        beta_post = trials[index] - successes[index] + beta
        pooled = float(alpha_post / (alpha_post + beta_post))
        raw = float(successes[index] / trials[index])
        estimates.append(
            GroupEstimate(
                name=group.name,
                n=group.n,
                raw_estimate=raw,
                pooled_estimate=pooled,
                ci_low=float(beta_dist.ppf(0.025, alpha_post, beta_post)),
                ci_high=float(beta_dist.ppf(0.975, alpha_post, beta_post)),
                shrinkage=float(concentration / (trials[index] + concentration)),
                movement=pooled - raw,
            )
        )

    between_group_sd = math.sqrt(alpha * beta / (concentration**2 * (concentration + 1)))
    return _assemble(
        dataset=dataset,
        grand_mean=float(grand_mean),
        between_group_sd=between_group_sd,
        estimates=estimates,
    )


def _assemble(
    dataset: HierarchicalDataset,
    grand_mean: float,
    between_group_sd: float,
    estimates: list[GroupEstimate],
) -> HierarchicalResult:
    pooling_index = float(np.mean([estimate.shrinkage for estimate in estimates]))
    result = HierarchicalResult(
        outcome=dataset.outcome,
        engine=Engine.ANALYTIC,
        grand_mean=grand_mean,
        between_group_sd=between_group_sd,
        n_groups=len(dataset.groups),
        total_n=int(sum(group.n for group in dataset.groups)),
        pooling_index=pooling_index,
        estimates=estimates,
        narration="",
    )
    result.narration = describe(result)
    return result
