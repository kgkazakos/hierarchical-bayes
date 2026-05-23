"""Core data structures for hierarchical-bayes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class OutcomeType(str, Enum):
    """The kind of outcome being modelled across groups."""

    CONTINUOUS = "continuous"
    BINARY = "binary"


class Engine(str, Enum):
    """Which estimation engine produced a result."""

    ANALYTIC = "analytic"
    MCMC = "mcmc"


@dataclass
class GroupData:
    """Observed summary for a single group (segment, cohort, market, ...).

    For a continuous outcome supply ``mean`` and (ideally) ``sd``.
    For a binary outcome supply ``successes``. ``n`` is always required.
    """

    name: str
    n: int
    mean: float | None = None
    sd: float | None = None
    successes: int | None = None


@dataclass
class HierarchicalDataset:
    """A collection of groups sharing a common outcome type."""

    outcome: OutcomeType
    groups: list[GroupData]
    outcome_name: str = "outcome"

    def __post_init__(self) -> None:
        if not self.groups:
            raise ValueError("Dataset must contain at least one group.")
        if len(self.groups) < 2:
            raise ValueError(
                "Partial pooling needs at least two groups — with one group there "
                "is nothing to pool toward."
            )


@dataclass
class GroupEstimate:
    """A per-group estimate after partial pooling.

    ``shrinkage`` is the fraction of the estimate drawn from the population
    (0.0 = the group's raw number is trusted as-is, 1.0 = fully pooled toward
    the grand mean). ``movement`` is ``pooled_estimate - raw_estimate``.
    """

    name: str
    n: int
    raw_estimate: float
    pooled_estimate: float
    ci_low: float
    ci_high: float
    shrinkage: float
    movement: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HierarchicalResult:
    """The full output of a partial-pooling fit."""

    outcome: OutcomeType
    engine: Engine
    grand_mean: float
    between_group_sd: float
    n_groups: int
    total_n: int
    pooling_index: float
    estimates: list[GroupEstimate]
    narration: str
    llm_narration: str | None = None
    diagnostics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "engine": self.engine.value,
            "grand_mean": self.grand_mean,
            "between_group_sd": self.between_group_sd,
            "n_groups": self.n_groups,
            "total_n": self.total_n,
            "pooling_index": self.pooling_index,
            "estimates": [estimate.as_dict() for estimate in self.estimates],
            "narration": self.narration,
            "llm_narration": self.llm_narration,
            "diagnostics": self.diagnostics,
        }


# --------------------------------------------------------------------------- #
# MaxDiff (best-worst scaling)
#
# MaxDiff data has a different shape from the grouped summaries above: it is a
# set of best-worst choices, one screen ("task") at a time, per respondent.
# Done properly it is itself a hierarchical model — item utilities pooled across
# respondents — which is why it lives in this package rather than alongside
# aggregate scoring tools.
# --------------------------------------------------------------------------- #


@dataclass
class MaxDiffTask:
    """One MaxDiff screen answered by one respondent.

    ``shown`` holds item indices (into :attr:`MaxDiffDataset.items`); ``best`` and
    ``worst`` are positions *within* ``shown`` (0-based), not item indices.
    """

    respondent: int
    shown: tuple[int, ...]
    best: int
    worst: int


@dataclass
class MaxDiffDataset:
    """Best-worst choices in long form, parsed to integer indices."""

    items: list[str]
    respondents: list[str]
    tasks: list[MaxDiffTask]
    set_size: int

    def __post_init__(self) -> None:
        if len(self.items) < 3:
            raise ValueError("MaxDiff needs at least three items to rank.")
        if not self.tasks:
            raise ValueError("MaxDiff dataset contains no tasks.")

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_respondents(self) -> int:
        return len(self.respondents)

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)


@dataclass
class ItemUtility:
    """Per-item output.

    ``count_score`` is the naive best-worst count baseline (always present).
    The ``hb_*`` fields are populated only by the hierarchical (MCMC) engine.
    """

    item: str
    count_score: float
    rank_count: int
    hb_utility: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    rank_hb: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MaxDiffResult:
    """The full output of a MaxDiff fit (aggregate or hierarchical)."""

    engine: str  # "aggregate" | "mcmc"
    n_items: int
    n_respondents: int
    n_tasks: int
    set_size: int
    items: list[ItemUtility]
    narration: str
    respondent_heterogeneity: float | None = None  # tau, MCMC only
    diagnostics: dict[str, Any] | None = None
    llm_narration: str | None = None
    respondent_utilities: list[dict[str, Any]] | None = None  # MCMC only

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "engine": self.engine,
            "n_items": self.n_items,
            "n_respondents": self.n_respondents,
            "n_tasks": self.n_tasks,
            "set_size": self.set_size,
            "items": [item.as_dict() for item in self.items],
            "respondent_heterogeneity": self.respondent_heterogeneity,
            "narration": self.narration,
            "llm_narration": self.llm_narration,
            "diagnostics": self.diagnostics,
        }
        if self.respondent_utilities is not None:
            payload["respondent_utilities"] = self.respondent_utilities
        return payload
