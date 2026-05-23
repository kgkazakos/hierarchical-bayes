from __future__ import annotations

import importlib.util

import pytest

from hbayes.llm import enrich
from hbayes.mcmc import run_mcmc
from hbayes.models import GroupData, HierarchicalDataset, OutcomeType

HAS_PYMC = importlib.util.find_spec("pymc") is not None
HAS_DSPY = importlib.util.find_spec("dspy") is not None


def _dataset():
    return HierarchicalDataset(
        outcome=OutcomeType.BINARY,
        groups=[GroupData("a", 100, successes=20), GroupData("b", 50, successes=20)],
    )


@pytest.mark.skipif(HAS_PYMC, reason="PyMC installed; importerror path not testable.")
def test_run_mcmc_requires_extra():
    with pytest.raises(ImportError, match="mcmc"):
        run_mcmc(_dataset(), draws=10, tune=10, chains=1)


@pytest.mark.mcmc
@pytest.mark.skipif(not HAS_PYMC, reason="PyMC not installed.")
def test_run_mcmc_smoke():
    result = run_mcmc(_dataset(), draws=200, tune=200, chains=2)
    assert result.engine.value == "mcmc"
    assert result.diagnostics is not None
    assert "max_r_hat" in result.diagnostics


@pytest.mark.skipif(HAS_DSPY, reason="dspy installed; importerror path not testable.")
def test_enrich_requires_extra():
    from hbayes.partial_pooling import fit

    result = fit(_dataset())
    with pytest.raises(ImportError):
        enrich(result, "anthropic/claude-sonnet-4-6")
