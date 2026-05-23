from __future__ import annotations

from hbayes.models import GroupData, HierarchicalDataset, OutcomeType
from hbayes.partial_pooling import fit


def _continuous(groups):
    return HierarchicalDataset(outcome=OutcomeType.CONTINUOUS, groups=groups)


def _binary(groups):
    return HierarchicalDataset(outcome=OutcomeType.BINARY, groups=groups)


def test_continuous_small_group_shrinks_more_than_large_group():
    # Same within-group sd, spread-out means so tau^2 > 0; only n differs.
    dataset = _continuous(
        [
            GroupData("big_low", 1000, mean=1.0, sd=1.0),
            GroupData("big_high", 1000, mean=6.0, sd=1.0),
            GroupData("small", 10, mean=8.0, sd=1.0),
            GroupData("mid", 200, mean=3.0, sd=1.0),
        ]
    )
    result = fit(dataset)
    by_name = {estimate.name: estimate for estimate in result.estimates}
    assert by_name["small"].shrinkage > by_name["big_low"].shrinkage
    assert by_name["small"].shrinkage > by_name["mid"].shrinkage


def test_continuous_pooled_estimate_lies_between_raw_and_grand_mean():
    dataset = _continuous(
        [
            GroupData("a", 1000, mean=2.0, sd=1.0),
            GroupData("b", 1000, mean=8.0, sd=1.0),
            GroupData("noisy", 8, mean=12.0, sd=1.0),
        ]
    )
    result = fit(dataset)
    noisy = next(e for e in result.estimates if e.name == "noisy")
    # The noisy group's raw value sits above the grand mean; pooling pulls it down.
    assert result.grand_mean < noisy.pooled_estimate < noisy.raw_estimate


def test_continuous_identical_means_collapse_to_grand_mean():
    dataset = _continuous(
        [
            GroupData("a", 100, mean=5.0, sd=1.0),
            GroupData("b", 120, mean=5.0, sd=1.0),
            GroupData("c", 90, mean=5.0, sd=1.0),
        ]
    )
    result = fit(dataset)
    assert result.between_group_sd == 0.0
    for estimate in result.estimates:
        assert abs(estimate.pooled_estimate - result.grand_mean) < 1e-9
        assert estimate.shrinkage == 1.0


def test_continuous_pooled_within_variance_fallback_for_missing_sd():
    # 'thin' has no sd; the model should borrow a pooled within-group variance.
    dataset = _continuous(
        [
            GroupData("a", 200, mean=2.0, sd=1.0),
            GroupData("b", 200, mean=6.0, sd=1.0),
            GroupData("thin", 5, mean=10.0, sd=None),
        ]
    )
    result = fit(dataset)
    thin = next(e for e in result.estimates if e.name == "thin")
    assert thin.shrinkage > 0.0


def test_binary_small_group_shrinks_more():
    dataset = _binary(
        [
            GroupData("big_a", 1000, successes=300),
            GroupData("big_b", 1000, successes=500),
            GroupData("tiny", 8, successes=1),
        ]
    )
    result = fit(dataset)
    by_name = {estimate.name: estimate for estimate in result.estimates}
    assert by_name["tiny"].shrinkage > by_name["big_a"].shrinkage


def test_binary_extreme_small_group_pulled_toward_population():
    dataset = _binary(
        [
            GroupData("base_a", 800, successes=240),  # 30%
            GroupData("base_b", 800, successes=280),  # 35%
            GroupData("zero", 5, successes=0),  # 0% raw, should be pulled up
        ]
    )
    result = fit(dataset)
    zero = next(e for e in result.estimates if e.name == "zero")
    assert zero.raw_estimate == 0.0
    assert zero.pooled_estimate > 0.0
    assert zero.movement > 0.0


def test_binary_credible_interval_within_unit_range():
    dataset = _binary(
        [
            GroupData("a", 100, successes=20),
            GroupData("b", 100, successes=40),
            GroupData("c", 12, successes=2),
        ]
    )
    result = fit(dataset)
    for estimate in result.estimates:
        assert 0.0 <= estimate.ci_low <= estimate.ci_high <= 1.0


def test_pooling_index_in_unit_interval():
    dataset = _binary(
        [
            GroupData("a", 100, successes=20),
            GroupData("b", 50, successes=25),
            GroupData("c", 12, successes=2),
        ]
    )
    result = fit(dataset)
    assert 0.0 <= result.pooling_index <= 1.0
    assert result.narration  # always populated


def test_narration_is_populated_on_fit():
    dataset = _continuous(
        [GroupData("a", 50, mean=3.0, sd=1.0), GroupData("b", 50, mean=5.0, sd=1.0)]
    )
    result = fit(dataset)
    assert "partial pooling" in result.narration
