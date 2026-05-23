"""Load grouped data from CSV or JSON into a :class:`HierarchicalDataset`.

Accepted shapes
---------------
Continuous, summary CSV:  ``group, mean, n[, sd]``
Continuous, raw CSV:      ``group, value``        (aggregated to mean/sd/n)
Binary, summary CSV:      ``group, successes, trials``
Binary, raw CSV:          ``group, outcome``      (0/1, aggregated to successes/n)
JSON:                     ``{"groups": [{"name": ..., "n": ..., ...}]}`` or a bare
                          list of group objects; a group may instead carry
                          ``"values": [...]`` for raw aggregation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .models import (
    GroupData,
    HierarchicalDataset,
    MaxDiffDataset,
    MaxDiffTask,
    OutcomeType,
)


def _pick(fields: list[str], candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in fields:
            return candidate
    return None


def load_dataset(
    path: str | Path,
    outcome: OutcomeType,
    outcome_name: str = "outcome",
) -> HierarchicalDataset:
    """Load a dataset from ``path``, dispatching on file extension."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        groups = _load_json(path, outcome)
    else:
        groups = _load_csv(path, outcome)
    return HierarchicalDataset(outcome=outcome, groups=groups, outcome_name=outcome_name)


def _load_csv(path: Path, outcome: OutcomeType) -> list[GroupData]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = [name.strip().lower() for name in (reader.fieldnames or [])]
        rows = [{key.strip().lower(): value for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError("CSV file contains no data rows.")

    group_key = _pick(fields, ["group", "segment", "name", "cohort"])
    if group_key is None:
        raise ValueError("Could not find a group column (expected: group, segment, name, or cohort).")

    if outcome == OutcomeType.CONTINUOUS:
        return _csv_continuous(rows, group_key, fields)
    return _csv_binary(rows, group_key, fields)


def _csv_continuous(rows: list[dict], group_key: str, fields: list[str]) -> list[GroupData]:
    if "value" in fields:
        buckets: dict[str, list[float]] = {}
        order: list[str] = []
        for row in rows:
            name = row[group_key]
            if name not in buckets:
                buckets[name] = []
                order.append(name)
            buckets[name].append(float(row["value"]))
        groups = []
        for name in order:
            values = np.array(buckets[name], dtype=float)
            sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
            groups.append(GroupData(name=name, n=len(values), mean=float(values.mean()), sd=sd))
        return groups

    mean_key = _pick(fields, ["mean", "avg", "average"])
    n_key = _pick(fields, ["n", "count", "size"])
    sd_key = _pick(fields, ["sd", "std", "stdev"])
    if mean_key is None or n_key is None:
        raise ValueError(
            "Continuous summary CSV needs 'mean' and 'n' columns (or a 'value' column for raw data)."
        )
    groups = []
    for row in rows:
        sd_value = row.get(sd_key) if sd_key else None
        sd = float(sd_value) if sd_value not in (None, "") else None
        groups.append(
            GroupData(
                name=row[group_key],
                n=int(float(row[n_key])),
                mean=float(row[mean_key]),
                sd=sd,
            )
        )
    return groups


def _csv_binary(rows: list[dict], group_key: str, fields: list[str]) -> list[GroupData]:
    success_key = _pick(fields, ["successes", "success", "conversions", "converted", "x"])
    trials_key = _pick(fields, ["trials", "n", "total", "count"])
    if success_key and trials_key:
        return [
            GroupData(
                name=row[group_key],
                n=int(float(row[trials_key])),
                successes=int(float(row[success_key])),
            )
            for row in rows
        ]

    outcome_key = _pick(fields, ["outcome", "value", "y"])
    if outcome_key:
        counts: dict[str, list[int]] = {}
        order: list[str] = []
        for row in rows:
            name = row[group_key]
            if name not in counts:
                counts[name] = [0, 0]  # successes, trials
                order.append(name)
            counts[name][1] += 1
            counts[name][0] += 1 if float(row[outcome_key]) >= 0.5 else 0
        return [GroupData(name=name, n=counts[name][1], successes=counts[name][0]) for name in order]

    raise ValueError(
        "Binary CSV needs 'successes'+'trials' columns, or a per-row 'outcome' (0/1) column."
    )


def _load_json(path: Path, outcome: OutcomeType) -> list[GroupData]:
    data = json.loads(path.read_text())
    raw_groups = data["groups"] if isinstance(data, dict) and "groups" in data else data
    groups = []
    for entry in raw_groups:
        name = entry.get("name") or entry.get("group") or entry.get("segment")
        if name is None:
            raise ValueError("Every JSON group needs a 'name' (or 'group'/'segment').")
        if "values" in entry:
            values = np.array(entry["values"], dtype=float)
            if outcome == OutcomeType.BINARY:
                groups.append(GroupData(name=name, n=len(values), successes=int(values.sum())))
            else:
                sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
                groups.append(
                    GroupData(name=name, n=len(values), mean=float(values.mean()), sd=sd)
                )
        elif outcome == OutcomeType.BINARY:
            trials = int(entry["n"] if "n" in entry else entry["trials"])
            groups.append(GroupData(name=name, n=trials, successes=int(entry["successes"])))
        else:
            sd_value = entry.get("sd")
            groups.append(
                GroupData(
                    name=name,
                    n=int(entry["n"]),
                    mean=float(entry["mean"]),
                    sd=float(sd_value) if sd_value is not None else None,
                )
            )
    return groups


def load_maxdiff(path: str | Path) -> MaxDiffDataset:
    """Load best-worst MaxDiff responses from a long-format CSV.

    Expected columns: ``respondent, task, item, best, worst`` where ``best`` and
    ``worst`` are 0/1 flags. Every row is one item shown on one screen; each
    (respondent, task) screen must contain exactly one best and one worst, and
    every screen must show the same number of items.
    """
    path = Path(path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = [name.strip().lower() for name in (reader.fieldnames or [])]
        rows = [{key.strip().lower(): value for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError("MaxDiff CSV contains no data rows.")

    respondent_key = _pick(fields, ["respondent", "respondent_id", "id", "panelist"])
    task_key = _pick(fields, ["task", "set", "screen", "question", "block"])
    item_key = _pick(fields, ["item", "attribute", "feature", "option"])
    best_key = _pick(fields, ["best", "most", "best_flag"])
    worst_key = _pick(fields, ["worst", "least", "worst_flag"])
    missing = [
        name
        for name, key in [
            ("respondent", respondent_key),
            ("task", task_key),
            ("item", item_key),
            ("best", best_key),
            ("worst", worst_key),
        ]
        if key is None
    ]
    if missing:
        raise ValueError(
            "MaxDiff CSV is missing required column(s): "
            + ", ".join(missing)
            + ". Expected respondent, task, item, best, worst."
        )

    item_index: dict[str, int] = {}
    items: list[str] = []
    respondent_index: dict[str, int] = {}
    respondents: list[str] = []
    screens: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    screen_order: list[tuple[str, str]] = []

    for row in rows:
        respondent = row[respondent_key]
        task = row[task_key]
        item = row[item_key]
        if item not in item_index:
            item_index[item] = len(items)
            items.append(item)
        if respondent not in respondent_index:
            respondent_index[respondent] = len(respondents)
            respondents.append(respondent)
        key = (respondent, task)
        if key not in screens:
            screens[key] = []
            screen_order.append(key)
        screens[key].append((item, _flag(row[best_key]), _flag(row[worst_key])))

    tasks: list[MaxDiffTask] = []
    set_sizes: set[int] = set()
    for key in screen_order:
        entries = screens[key]
        set_sizes.add(len(entries))
        shown = tuple(item_index[item] for item, _, _ in entries)
        best_positions = [position for position, (_, best, _) in enumerate(entries) if best]
        worst_positions = [position for position, (_, _, worst) in enumerate(entries) if worst]
        if len(best_positions) != 1 or len(worst_positions) != 1:
            respondent, task = key
            raise ValueError(
                f"Respondent {respondent!r}, task {task!r} must have exactly one best and "
                f"one worst (got {len(best_positions)} best, {len(worst_positions)} worst)."
            )
        tasks.append(
            MaxDiffTask(
                respondent=respondent_index[key[0]],
                shown=shown,
                best=best_positions[0],
                worst=worst_positions[0],
            )
        )

    if len(set_sizes) != 1:
        raise ValueError(
            "Every MaxDiff screen must show the same number of items; found sizes "
            f"{sorted(set_sizes)}."
        )

    return MaxDiffDataset(
        items=items,
        respondents=respondents,
        tasks=tasks,
        set_size=set_sizes.pop(),
    )


def _flag(value: object) -> int:
    """Coerce a best/worst cell to 0/1, tolerating blanks and text."""
    if value in (None, ""):
        return 0
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "best", "worst", "x"):
        return 1
    try:
        return 1 if float(text) >= 0.5 else 0
    except ValueError:
        return 0
