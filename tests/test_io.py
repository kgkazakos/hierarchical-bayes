from __future__ import annotations

import json
from pathlib import Path

from hbayes.io import load_dataset
from hbayes.models import OutcomeType

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_continuous_summary_csv():
    dataset = load_dataset(FIXTURES / "segment_ratings.csv", OutcomeType.CONTINUOUS)
    assert dataset.outcome == OutcomeType.CONTINUOUS
    assert len(dataset.groups) == 6
    enterprise = next(g for g in dataset.groups if g.name == "Enterprise")
    assert enterprise.n == 540
    assert enterprise.mean == 4.2
    assert enterprise.sd == 0.9


def test_load_continuous_long_csv_aggregates():
    dataset = load_dataset(FIXTURES / "ratings_long.csv", OutcomeType.CONTINUOUS)
    by_name = {g.name: g for g in dataset.groups}
    assert by_name["A"].n == 4
    assert abs(by_name["A"].mean - 4.5) < 1e-9
    assert by_name["A"].sd is not None


def test_load_binary_summary_csv():
    dataset = load_dataset(FIXTURES / "segment_conversions.csv", OutcomeType.BINARY)
    gov = next(g for g in dataset.groups if g.name == "Government")
    assert gov.n == 10
    assert gov.successes == 4


def test_load_binary_long_csv_aggregates():
    dataset = load_dataset(FIXTURES / "conversions_long.csv", OutcomeType.BINARY)
    by_name = {g.name: g for g in dataset.groups}
    assert by_name["A"].n == 4
    assert by_name["A"].successes == 3
    assert by_name["B"].successes == 1


def test_load_json_dict(tmp_path):
    payload = {
        "groups": [
            {"name": "x", "n": 100, "mean": 3.0, "sd": 1.0},
            {"name": "y", "n": 20, "mean": 5.0, "sd": 1.2},
        ]
    }
    path = tmp_path / "data.json"
    path.write_text(json.dumps(payload))
    dataset = load_dataset(path, OutcomeType.CONTINUOUS)
    assert len(dataset.groups) == 2
    assert dataset.groups[1].name == "y"
    assert dataset.groups[1].mean == 5.0


def test_load_json_values_aggregation_binary(tmp_path):
    payload = [
        {"name": "a", "values": [1, 0, 1, 1]},
        {"name": "b", "values": [0, 0, 1]},
    ]
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(payload))
    dataset = load_dataset(path, OutcomeType.BINARY)
    by_name = {g.name: g for g in dataset.groups}
    assert by_name["a"].successes == 3
    assert by_name["a"].n == 4
