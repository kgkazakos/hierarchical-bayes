"""Small helpers for interrogating a partial-pooling result."""

from __future__ import annotations

from typing import Any

from .models import GroupEstimate, HierarchicalResult


def most_pooled(result: HierarchicalResult) -> GroupEstimate | None:
    """The group whose estimate leaned most on the population."""
    if not result.estimates:
        return None
    return max(result.estimates, key=lambda estimate: estimate.shrinkage)


def least_pooled(result: HierarchicalResult) -> GroupEstimate | None:
    """The group that stood most on its own data."""
    if not result.estimates:
        return None
    return min(result.estimates, key=lambda estimate: estimate.shrinkage)


def n_substantially_pooled(result: HierarchicalResult, threshold: float = 0.2) -> int:
    """Count groups that drew at least ``threshold`` of their estimate from the population."""
    return sum(1 for estimate in result.estimates if estimate.shrinkage >= threshold)


def pooling_comparison(result: HierarchicalResult) -> list[dict[str, Any]]:
    """Side-by-side of no-pooling (raw), partial pooling, and complete pooling."""
    return [
        {
            "name": estimate.name,
            "n": estimate.n,
            "no_pooling": estimate.raw_estimate,
            "partial_pooling": estimate.pooled_estimate,
            "complete_pooling": result.grand_mean,
            "shrinkage": estimate.shrinkage,
            "movement": estimate.movement,
        }
        for estimate in result.estimates
    ]
