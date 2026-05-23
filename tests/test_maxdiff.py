from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from hbayes.io import load_maxdiff
from hbayes.maxdiff import aggregate, fit_maxdiff
from hbayes.models import MaxDiffDataset, MaxDiffTask

FIXTURES = Path(__file__).parent / "fixtures"
HAS_PYMC = importlib.util.find_spec("pymc") is not None

# The fixture encodes a known utility ranking, recovered by both engines:
# Price > Integrations > Speed > Design > Support.
EXPECTED_ORDER = ["Price", "Integrations", "Speed", "Design", "Support"]


def _toy_dataset() -> MaxDiffDataset:
    # Three respondents, item 0 always best, item 2 always worst.
    tasks = [
        MaxDiffTask(respondent=r, shown=(0, 1, 2), best=0, worst=2)
        for r in range(3)
    ]
    return MaxDiffDataset(
        items=["A", "B", "C"],
        respondents=["r0", "r1", "r2"],
        tasks=tasks,
        set_size=3,
    )


# --------------------------------------------------------------------------- #
# loader
# --------------------------------------------------------------------------- #
def test_load_maxdiff_shape():
    dataset = load_maxdiff(FIXTURES / "maxdiff_responses.csv")
    assert dataset.n_items == 5
    assert dataset.n_respondents == 12
    assert dataset.n_tasks == 72
    assert dataset.set_size == 4
    assert set(dataset.items) == set(EXPECTED_ORDER)


def test_load_maxdiff_one_best_one_worst_per_screen():
    dataset = load_maxdiff(FIXTURES / "maxdiff_responses.csv")
    for task in dataset.tasks:
        assert 0 <= task.best < len(task.shown)
        assert 0 <= task.worst < len(task.shown)
        assert task.best != task.worst


def test_load_maxdiff_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("respondent,task,item\nr0,1,A\n")
    with pytest.raises(ValueError, match="missing required column"):
        load_maxdiff(bad)


def test_load_maxdiff_rejects_two_best(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "respondent,task,item,best,worst\n"
        "r0,1,A,1,0\n"
        "r0,1,B,1,0\n"
        "r0,1,C,0,1\n"
    )
    with pytest.raises(ValueError, match="exactly one best"):
        load_maxdiff(bad)


def test_load_maxdiff_rejects_ragged_set_size(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "respondent,task,item,best,worst\n"
        "r0,1,A,1,0\n"
        "r0,1,B,0,1\n"
        "r0,1,C,0,0\n"
        "r0,2,A,1,0\n"
        "r0,2,B,0,1\n"
    )
    with pytest.raises(ValueError, match="same number of items"):
        load_maxdiff(bad)


# --------------------------------------------------------------------------- #
# aggregate (offline, CI-safe)
# --------------------------------------------------------------------------- #
def test_aggregate_recovers_known_ranking():
    dataset = load_maxdiff(FIXTURES / "maxdiff_responses.csv")
    result = aggregate(dataset)
    assert result.engine == "aggregate"
    ranked = [item.item for item in result.items]
    assert ranked == EXPECTED_ORDER


def test_aggregate_count_scores_in_range():
    dataset = load_maxdiff(FIXTURES / "maxdiff_responses.csv")
    result = aggregate(dataset)
    for item in result.items:
        assert -1.0 <= item.count_score <= 1.0
        assert item.hb_utility is None  # aggregate fills only count fields


def test_aggregate_toy_extremes():
    result = aggregate(_toy_dataset())
    ranked = [item.item for item in result.items]
    assert ranked[0] == "A"
    assert ranked[-1] == "C"


def test_aggregate_to_dict_roundtrip():
    result = aggregate(_toy_dataset())
    payload = result.to_dict()
    assert payload["engine"] == "aggregate"
    assert len(payload["items"]) == 3
    assert "respondent_utilities" not in payload  # aggregate carries none


def test_dataset_requires_three_items():
    with pytest.raises(ValueError, match="at least three"):
        MaxDiffDataset(
            items=["A", "B"],
            respondents=["r0"],
            tasks=[MaxDiffTask(respondent=0, shown=(0, 1), best=0, worst=1)],
            set_size=2,
        )


# --------------------------------------------------------------------------- #
# hierarchical Bayes (needs the [mcmc] extra)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(HAS_PYMC, reason="PyMC installed; importerror path not testable.")
def test_fit_maxdiff_requires_extra():
    with pytest.raises(ImportError, match="mcmc"):
        fit_maxdiff(_toy_dataset(), draws=10, tune=10, chains=1)


@pytest.mark.mcmc
@pytest.mark.skipif(not HAS_PYMC, reason="PyMC not installed.")
def test_fit_maxdiff_smoke_and_ranking():
    dataset = load_maxdiff(FIXTURES / "maxdiff_responses.csv")
    result = fit_maxdiff(dataset, draws=300, tune=300, chains=2, seed=11)
    assert result.engine == "mcmc"
    # Top item should be Price even at low draws (strong signal in the fixture).
    assert result.items[0].item == "Price"
    # Utilities are zero-sum by construction.
    assert abs(sum(item.hb_utility for item in result.items)) < 1e-6
    # Per-respondent utilities and diagnostics are populated.
    assert result.respondent_utilities is not None
    assert len(result.respondent_utilities) == dataset.n_respondents
    assert result.diagnostics is not None
    assert "max_r_hat" in result.diagnostics
    assert result.respondent_heterogeneity is not None
