from __future__ import annotations

from hbayes.diagnostics import (
    least_pooled,
    most_pooled,
    n_substantially_pooled,
    pooling_comparison,
)
from hbayes.models import (
    Engine,
    GroupEstimate,
    HierarchicalResult,
    OutcomeType,
)
from hbayes.narrate import describe


def _result():
    estimates = [
        GroupEstimate("big", 1000, 0.30, 0.31, 0.28, 0.34, 0.05, 0.01),
        GroupEstimate("mid", 100, 0.50, 0.45, 0.38, 0.52, 0.30, -0.05),
        GroupEstimate("tiny", 8, 0.10, 0.28, 0.12, 0.46, 0.80, 0.18),
    ]
    return HierarchicalResult(
        outcome=OutcomeType.BINARY,
        engine=Engine.ANALYTIC,
        grand_mean=0.31,
        between_group_sd=0.08,
        n_groups=3,
        total_n=1108,
        pooling_index=0.38,
        estimates=estimates,
        narration="",
    )


def test_most_and_least_pooled():
    result = _result()
    assert most_pooled(result).name == "tiny"
    assert least_pooled(result).name == "big"


def test_n_substantially_pooled():
    result = _result()
    assert n_substantially_pooled(result, 0.2) == 2
    assert n_substantially_pooled(result, 0.5) == 1


def test_pooling_comparison_shape():
    rows = pooling_comparison(_result())
    assert len(rows) == 3
    assert set(rows[0]) == {
        "name",
        "n",
        "no_pooling",
        "partial_pooling",
        "complete_pooling",
        "shrinkage",
        "movement",
    }


def test_describe_mentions_extreme_groups():
    text = describe(_result())
    assert "tiny" in text
    assert "big" in text
    assert "%" in text  # binary outcome is rendered as percentages
