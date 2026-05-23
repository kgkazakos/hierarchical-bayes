from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from hbayes.cli import cli, main

FIXTURES = Path(__file__).parent / "fixtures"

HAS_PYMC = importlib.util.find_spec("pymc") is not None
HAS_DSPY = importlib.util.find_spec("dspy") is not None


def test_cli_json_output_continuous():
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["--data", str(FIXTURES / "segment_ratings.csv"), "--outcome", "continuous", "--json-output"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["outcome"] == "continuous"
    assert payload["engine"] == "analytic"
    assert payload["n_groups"] == 6
    assert payload["llm_narration"] is None


def test_cli_json_output_binary():
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["--data", str(FIXTURES / "segment_conversions.csv"), "--outcome", "binary", "--json-output"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["outcome"] == "binary"
    assert len(payload["estimates"]) == 6


def test_cli_rich_output_runs():
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["--data", str(FIXTURES / "segment_ratings.csv"), "--outcome", "continuous"],
    )
    assert result.exit_code == 0, result.output
    assert "Population estimate" in result.output


@pytest.mark.skipif(HAS_PYMC, reason="PyMC is installed; degradation path not exercised.")
def test_cli_mcmc_engine_degrades_without_pymc():
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "--data",
            str(FIXTURES / "segment_conversions.csv"),
            "--outcome",
            "binary",
            "--engine",
            "mcmc",
        ],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, ImportError)
    assert "mcmc" in str(result.exception)


@pytest.mark.skipif(HAS_DSPY, reason="dspy is installed; degradation path not exercised.")
def test_cli_llm_backend_degrades_without_dspy():
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "--data",
            str(FIXTURES / "segment_conversions.csv"),
            "--outcome",
            "binary",
            "--json-output",
            "--llm-backend",
            "anthropic/claude-sonnet-4-6",
        ],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, ImportError)


def test_cli_maxdiff_aggregate_json():
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["maxdiff", "--data", str(FIXTURES / "maxdiff_responses.csv"), "--json-output"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["engine"] == "aggregate"
    assert payload["n_items"] == 5
    assert payload["items"][0]["item"] == "Price"
    assert payload["items"][0]["rank_count"] == 1


def test_cli_maxdiff_aggregate_rich_runs():
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["maxdiff", "--data", str(FIXTURES / "maxdiff_responses.csv")],
    )
    assert result.exit_code == 0, result.output
    assert "Price" in result.output


def test_cli_pool_subcommand_json():
    runner = CliRunner()
    result = runner.invoke(
        cli,
        [
            "pool",
            "--data",
            str(FIXTURES / "segment_ratings.csv"),
            "--outcome",
            "continuous",
            "--json-output",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["outcome"] == "continuous"
    assert payload["n_groups"] == 6


@pytest.mark.skipif(HAS_PYMC, reason="PyMC is installed; degradation path not exercised.")
def test_cli_maxdiff_mcmc_degrades_without_pymc():
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["maxdiff", "--data", str(FIXTURES / "maxdiff_responses.csv"), "--engine", "mcmc"],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, ImportError)
    assert "mcmc" in str(result.exception)
