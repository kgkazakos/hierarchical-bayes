"""Minimal end-to-end example: partial-pool conversion rates across segments.

Run with:  python examples/basic_usage.py
"""

from __future__ import annotations

from hbayes import fit
from hbayes.diagnostics import pooling_comparison
from hbayes.models import GroupData, HierarchicalDataset, OutcomeType

# Six segments. Two are large and trustworthy; the rest are thin — exactly the
# situation where reading raw conversion rates straight off the table misleads.
dataset = HierarchicalDataset(
    outcome=OutcomeType.BINARY,
    groups=[
        GroupData("Enterprise", 1500, successes=120),
        GroupData("SMB", 600, successes=114),
        GroupData("Startup", 45, successes=14),
        GroupData("Healthcare", 18, successes=1),
        GroupData("Education", 320, successes=42),
        GroupData("Government", 10, successes=4),
    ],
)

result = fit(dataset)

print(f"Population conversion rate: {result.grand_mean:.1%}")
print(f"Between-segment SD (tau):   {result.between_group_sd:.1%}\n")

print(f"{'segment':<12}{'raw':>8}{'pooled':>9}{'shrinkage':>11}")
for row in pooling_comparison(result):
    print(
        f"{row['name']:<12}"
        f"{row['no_pooling']:>8.1%}"
        f"{row['partial_pooling']:>9.1%}"
        f"{row['shrinkage']:>10.0%}"
    )

print("\n" + result.narration)


# --------------------------------------------------------------------------- #
# MaxDiff: aggregate best-worst counting (offline). For per-respondent
# utilities and credible intervals, install the [mcmc] extra and swap in
# fit_maxdiff (see the commented block below).
# --------------------------------------------------------------------------- #
from pathlib import Path  # noqa: E402

from hbayes import aggregate, load_maxdiff  # noqa: E402

fixture = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "maxdiff_responses.csv"
if fixture.exists():
    maxdiff = load_maxdiff(fixture)
    md_result = aggregate(maxdiff)

    print("\n\nMaxDiff — aggregate best-worst ranking")
    print(f"{'rank':<6}{'item':<16}{'count score':>12}")
    for item in md_result.items:
        print(f"{item.rank_count:<6}{item.item:<16}{item.count_score:>+12.3f}")

    # With the [mcmc] extra you get hierarchical utilities instead:
    #   from hbayes import fit_maxdiff
    #   hb = fit_maxdiff(maxdiff)
    #   for r in hb.respondent_utilities:
    #       print(r["respondent"], r["utilities"])

