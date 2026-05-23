"""hierarchical-bayes — partial pooling for noisy per-group estimates.

The S5 capstone of the CPR Orbital series: the method spine behind proper
MaxDiff utilities and trustworthy segment estimates.
"""

from __future__ import annotations

from .diagnostics import (
    least_pooled,
    most_pooled,
    n_substantially_pooled,
    pooling_comparison,
)
from .io import load_dataset, load_maxdiff
from .maxdiff import aggregate, describe_maxdiff, fit_maxdiff
from .models import (
    Engine,
    GroupData,
    GroupEstimate,
    HierarchicalDataset,
    HierarchicalResult,
    ItemUtility,
    MaxDiffDataset,
    MaxDiffResult,
    MaxDiffTask,
    OutcomeType,
)
from .narrate import describe
from .partial_pooling import fit

__version__ = "0.1.0"

__all__ = [
    "Engine",
    "GroupData",
    "GroupEstimate",
    "HierarchicalDataset",
    "HierarchicalResult",
    "ItemUtility",
    "MaxDiffDataset",
    "MaxDiffResult",
    "MaxDiffTask",
    "OutcomeType",
    "aggregate",
    "describe",
    "describe_maxdiff",
    "fit",
    "fit_maxdiff",
    "least_pooled",
    "load_dataset",
    "load_maxdiff",
    "most_pooled",
    "n_substantially_pooled",
    "pooling_comparison",
]
