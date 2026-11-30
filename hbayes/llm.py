"""Optional LLM narration layer.

Strictly additive: the rule-based :func:`hbayes.narrate.describe` always runs and
is what populates ``result.narration``. This module produces a richer narrative
in ``result.llm_narration`` *only* when a backend is explicitly requested. With
no backend, ``llm_narration`` stays ``None`` in the JSON output.

Backends (LiteLLM model strings), each behind an optional extra::

    pip install hierarchical-bayes[openai]      # openai/gpt-4o-mini
    pip install hierarchical-bayes[anthropic]   # anthropic/claude-sonnet-4-6
    pip install hierarchical-bayes[gemini]      # gemini/gemini-4-hydrogen
"""

from __future__ import annotations

from .diagnostics import pooling_comparison
from .models import HierarchicalResult, MaxDiffResult


def _summarise(result: HierarchicalResult) -> str:
    lines = [
        f"Outcome type: {result.outcome.value}",
        f"Engine: {result.engine.value}",
        f"Groups: {result.n_groups}, total N: {result.total_n}",
        f"Population estimate (grand mean): {result.grand_mean:.4f}",
        f"Between-group SD (tau): {result.between_group_sd:.4f}",
        f"Mean shrinkage across groups: {result.pooling_index:.3f}",
        "Per-group (name | n | raw | pooled | shrinkage):",
    ]
    for row in pooling_comparison(result):
        lines.append(
            f"  {row['name']} | n={row['n']} | raw={row['no_pooling']:.4f} | "
            f"pooled={row['partial_pooling']:.4f} | shrinkage={row['shrinkage']:.3f}"
        )
    return "\n".join(lines)


def _summarise_maxdiff(result: MaxDiffResult) -> str:
    lines = [
        "Analysis: MaxDiff (best-worst scaling)",
        f"Engine: {result.engine}",
        f"Items: {result.n_items}, respondents: {result.n_respondents}, tasks: {result.n_tasks}",
    ]
    if result.respondent_heterogeneity is not None:
        lines.append(f"Between-respondent spread (tau): {result.respondent_heterogeneity:.4f}")
    if result.engine == "mcmc":
        lines.append("Per-item (rank | item | HB utility | 95% CI | count score | count rank):")
        for item in result.items:
            lines.append(
                f"  {item.rank_hb} | {item.item} | hb={item.hb_utility:+.4f} | "
                f"CI=[{item.ci_low:+.4f}, {item.ci_high:+.4f}] | "
                f"count={item.count_score:+.4f} | count_rank={item.rank_count}"
            )
    else:
        lines.append("Per-item (rank | item | count score):")
        for item in result.items:
            lines.append(f"  {item.rank_count} | {item.item} | count={item.count_score:+.4f}")
    return "\n".join(lines)


def enrich(result: HierarchicalResult | MaxDiffResult, backend: str) -> str:
    """Return an LLM-written narrative for ``result`` using ``backend``.

    Handles both partial-pooling (:class:`HierarchicalResult`) and MaxDiff
    (:class:`MaxDiffResult`) outputs.
    """
    try:
        import dspy
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "LLM narration needs an optional LLM extra, e.g. "
            "pip install hierarchical-bayes[anthropic]"
        ) from error

    dspy.configure(lm=dspy.LM(backend))

    if isinstance(result, MaxDiffResult):
        summary = _summarise_maxdiff(result)
    else:
        summary = _summarise(result)

    class NarrateResult(dspy.Signature):
        """Explain a hierarchical Bayesian product-research result to a UX researcher.

        The result is either a partial-pooling fit (segment estimates shrunk
        toward the population) or a MaxDiff fit (items ranked by best-worst
        choice, optionally with per-respondent utilities). Be concrete and honest
        about uncertainty: emphasise what was pulled toward the population and
        why (small or noisy samples), and frame credible intervals as ranges, not
        verdicts.
        """

        result_summary: str = dspy.InputField(desc="Structured partial-pooling or MaxDiff output.")
        narrative: str = dspy.OutputField(desc="A short, plain-language reading for a researcher.")

    narrator = dspy.ChainOfThought(NarrateResult)
    return narrator(result_summary=summary).narrative
