from __future__ import annotations

import pytest

from hbayes.models import (
    Engine,
    GroupData,
    GroupEstimate,
    HierarchicalDataset,
    HierarchicalResult,
    OutcomeType,
)


def test_dataset_requires_at_least_two_groups():
    with pytest.raises(ValueError):
        HierarchicalDataset(outcome=OutcomeType.CONTINUOUS, groups=[GroupData("only", 10, mean=1.0)])


def test_dataset_rejects_empty():
    with pytest.raises(ValueError):
        HierarchicalDataset(outcome=OutcomeType.CONTINUOUS, groups=[])


def test_estimate_as_dict_round_trips():
    estimate = GroupEstimate("seg", 12, 0.4, 0.45, 0.3, 0.6, 0.5, 0.05)
    data = estimate.as_dict()
    assert data["name"] == "seg"
    assert data["shrinkage"] == 0.5


def test_result_to_dict_is_json_serialisable():
    estimate = GroupEstimate("seg", 12, 0.4, 0.45, 0.3, 0.6, 0.5, 0.05)
    result = HierarchicalResult(
        outcome=OutcomeType.BINARY,
        engine=Engine.ANALYTIC,
        grand_mean=0.42,
        between_group_sd=0.1,
        n_groups=1,
        total_n=12,
        pooling_index=0.5,
        estimates=[estimate],
        narration="some reading",
    )
    payload = result.to_dict()
    assert payload["outcome"] == "binary"
    assert payload["engine"] == "analytic"
    assert payload["llm_narration"] is None
    assert payload["estimates"][0]["name"] == "seg"
