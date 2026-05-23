"""Rule-based, always-offline narration of a partial-pooling result.

This is deliberately templated rather than generative: it works with zero API
calls and is deterministic, so it can run in CI and ship in JSON output. The
optional LLM layer (``hbayes.llm``) produces a richer narrative on top of the
same structured result.
"""

from __future__ import annotations

from typing import Callable

from .diagnostics import least_pooled, most_pooled, n_substantially_pooled
from .models import HierarchicalResult, OutcomeType


def _formatter(outcome: OutcomeType) -> Callable[[float], str]:
    if outcome == OutcomeType.BINARY:
        return lambda value: f"{value * 100:.1f}%"
    return lambda value: f"{value:.3f}"


def describe(result: HierarchicalResult) -> str:
    """Return a short plain-language reading of what the pooling did."""
    fmt = _formatter(result.outcome)
    quantity = "rate" if result.outcome == OutcomeType.BINARY else "mean"
    lines: list[str] = []

    lines.append(
        f"Across {result.n_groups} groups (N={result.total_n}), partial pooling put "
        f"the population {quantity} at {fmt(result.grand_mean)}, with between-group "
        f"variation (tau) of {fmt(result.between_group_sd)}."
    )

    top = most_pooled(result)
    bottom = least_pooled(result)

    if top is not None:
        lines.append(
            f"The most heavily pooled group was '{top.name}' (n={top.n}): its raw "
            f"value of {fmt(top.raw_estimate)} was pulled to {fmt(top.pooled_estimate)} "
            f"— the model treated that raw number as too thin to trust on its own "
            f"({top.shrinkage * 100:.0f}% of the estimate comes from the population)."
        )

    if bottom is not None and top is not None and bottom.name != top.name:
        lines.append(
            f"The least pooled was '{bottom.name}' (n={bottom.n}): essentially "
            f"unchanged at {fmt(bottom.pooled_estimate)} ({bottom.shrinkage * 100:.0f}% "
            f"pooled), because it carried enough data to stand on its own."
        )

    moved = n_substantially_pooled(result, 0.2)
    lines.append(
        f"{moved} of {result.n_groups} groups drew at least 20% of their estimate from "
        f"the population — those are the segments where the naive raw number would have "
        f"misled you most."
    )

    return " ".join(lines)
