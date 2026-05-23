"""Command-line interface for hierarchical-bayes.

Two subcommands, one per workflow:

* ``hbayes pool`` — partial-pool noisy per-group estimates (continuous or binary)
  toward the population. The original, flat-flag command.
* ``hbayes maxdiff`` — best-worst scaling, either aggregate counting (offline) or
  a hierarchical multinomial-logit fit (needs the ``[mcmc]`` extra).
"""

from __future__ import annotations

import json

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .io import load_dataset, load_maxdiff
from .models import HierarchicalResult, MaxDiffResult, OutcomeType
from .partial_pooling import fit


# --------------------------------------------------------------------------- #
# pool (partial pooling)
# --------------------------------------------------------------------------- #
def _format_value(result: HierarchicalResult):
    if result.outcome == OutcomeType.BINARY:
        return lambda value: f"{value * 100:.1f}%"
    return lambda value: f"{value:.3f}"


def _render(result: HierarchicalResult) -> None:
    console = Console()
    fmt = _format_value(result)

    header = (
        f"[bold]Population estimate:[/bold] {fmt(result.grand_mean)}    "
        f"[bold]Between-group SD (tau):[/bold] {fmt(result.between_group_sd)}    "
        f"[bold]Mean shrinkage:[/bold] {result.pooling_index * 100:.0f}%"
    )
    title = (
        f"hierarchical-bayes · {result.engine.value} · "
        f"{result.n_groups} groups, N={result.total_n}"
    )
    console.print(Panel(header, title=title, border_style="cyan"))

    table = Table(show_lines=False, header_style="bold")
    table.add_column("Group")
    table.add_column("n", justify="right")
    table.add_column("Raw", justify="right")
    table.add_column("Pooled", justify="right")
    table.add_column("95% interval", justify="right")
    table.add_column("Shrinkage", justify="right")
    for estimate in result.estimates:
        shrink_pct = estimate.shrinkage * 100
        shrink_style = "red" if shrink_pct >= 50 else ("yellow" if shrink_pct >= 20 else "green")
        table.add_row(
            estimate.name,
            str(estimate.n),
            fmt(estimate.raw_estimate),
            fmt(estimate.pooled_estimate),
            f"[{fmt(estimate.ci_low)}, {fmt(estimate.ci_high)}]",
            f"[{shrink_style}]{shrink_pct:.0f}%[/{shrink_style}]",
        )
    console.print(table)

    console.print(Panel(result.narration, title="Reading", border_style="green"))
    if result.diagnostics is not None:
        diag = result.diagnostics
        status = "converged" if diag.get("converged") else "CHECK — did not cleanly converge"
        console.print(
            Panel(
                f"max R-hat: {diag.get('max_r_hat'):.4f}    min ESS: {diag.get('min_ess_bulk'):.0f}    "
                f"divergences: {diag.get('divergences')}    [bold]{status}[/bold]",
                title="MCMC diagnostics",
                border_style="magenta",
            )
        )
    if result.llm_narration:
        console.print(Panel(result.llm_narration, title="LLM reading", border_style="blue"))


@click.command()
@click.option("--data", "data_path", required=True, type=click.Path(exists=True), help="CSV or JSON input.")
@click.option(
    "--outcome",
    type=click.Choice(["continuous", "binary"]),
    required=True,
    help="continuous (means/ratings) or binary (conversion/success rates).",
)
@click.option(
    "--engine",
    type=click.Choice(["analytic", "mcmc"]),
    default="analytic",
    show_default=True,
    help="analytic empirical-Bayes (offline) or full PyMC sampling (needs [mcmc]).",
)
@click.option("--llm-backend", default=None, help="Optional LiteLLM model string for a richer narrative.")
@click.option("--draws", default=2000, show_default=True, help="MCMC draws per chain.")
@click.option("--tune", default=1000, show_default=True, help="MCMC tuning steps.")
@click.option("--json-output", is_flag=True, help="Emit JSON only (CI-friendly, deterministic).")
def main(
    data_path: str,
    outcome: str,
    engine: str,
    llm_backend: str | None,
    draws: int,
    tune: int,
    json_output: bool,
) -> None:
    """Partial-pool noisy per-group estimates toward the population.

    Reach for this when some of your segments are too small to trust on their
    own — each one borrows strength from the others instead of being read off a
    handful of responses.
    """
    dataset = load_dataset(data_path, OutcomeType(outcome))

    if engine == "mcmc":
        from .mcmc import run_mcmc

        result = run_mcmc(dataset, draws=draws, tune=tune)
    else:
        result = fit(dataset)

    if llm_backend:
        from .llm import enrich

        result.llm_narration = enrich(result, llm_backend)

    if json_output:
        click.echo(json.dumps(result.to_dict(), indent=2))
        return

    _render(result)


# --------------------------------------------------------------------------- #
# maxdiff (best-worst scaling)
# --------------------------------------------------------------------------- #
def _render_maxdiff(result: MaxDiffResult) -> None:
    console = Console()
    is_hb = result.engine == "mcmc"

    header = (
        f"[bold]Items:[/bold] {result.n_items}    "
        f"[bold]Respondents:[/bold] {result.n_respondents}    "
        f"[bold]Tasks:[/bold] {result.n_tasks}    "
        f"[bold]Set size:[/bold] {result.set_size}"
    )
    if is_hb and result.respondent_heterogeneity is not None:
        header += f"    [bold]Between-respondent spread (tau):[/bold] {result.respondent_heterogeneity:.2f}"
    title = f"hierarchical-bayes · maxdiff · {result.engine}"
    console.print(Panel(header, title=title, border_style="cyan"))

    table = Table(show_lines=False, header_style="bold")
    if is_hb:
        table.add_column("Rank", justify="right")
        table.add_column("Item")
        table.add_column("HB utility", justify="right")
        table.add_column("95% interval", justify="right")
        table.add_column("Count score", justify="right")
        table.add_column("Count rank", justify="right")
        for item in result.items:
            moved = item.rank_hb != item.rank_count
            move_note = f"[yellow]{item.rank_count}[/yellow]" if moved else f"{item.rank_count}"
            table.add_row(
                str(item.rank_hb),
                item.item,
                f"{item.hb_utility:+.3f}",
                f"[{item.ci_low:+.3f}, {item.ci_high:+.3f}]",
                f"{item.count_score:+.3f}",
                move_note,
            )
    else:
        table.add_column("Rank", justify="right")
        table.add_column("Item")
        table.add_column("Count score", justify="right")
        for item in result.items:
            table.add_row(str(item.rank_count), item.item, f"{item.count_score:+.3f}")
    console.print(table)

    console.print(Panel(result.narration, title="Reading", border_style="green"))
    if result.diagnostics is not None:
        diag = result.diagnostics
        status = "converged" if diag.get("converged") else "CHECK — did not cleanly converge"
        console.print(
            Panel(
                f"max R-hat: {diag.get('max_r_hat'):.4f}    min ESS: {diag.get('min_ess_bulk'):.0f}    "
                f"divergences: {diag.get('divergences')}    [bold]{status}[/bold]",
                title="MCMC diagnostics",
                border_style="magenta",
            )
        )
    if result.llm_narration:
        console.print(Panel(result.llm_narration, title="LLM reading", border_style="blue"))


@click.command(name="maxdiff")
@click.option(
    "--data",
    "data_path",
    required=True,
    type=click.Path(exists=True),
    help="Long-form best-worst CSV/JSON.",
)
@click.option(
    "--engine",
    type=click.Choice(["aggregate", "mcmc"]),
    default="aggregate",
    show_default=True,
    help="aggregate best-worst counting (offline) or hierarchical Bayes (needs [mcmc]).",
)
@click.option("--llm-backend", default=None, help="Optional LiteLLM model string for a richer narrative.")
@click.option("--draws", default=1000, show_default=True, help="MCMC draws per chain.")
@click.option("--tune", default=1000, show_default=True, help="MCMC tuning steps.")
@click.option("--json-output", is_flag=True, help="Emit JSON only (CI-friendly, deterministic).")
def maxdiff_command(
    data_path: str,
    engine: str,
    llm_backend: str | None,
    draws: int,
    tune: int,
    json_output: bool,
) -> None:
    """Best-worst scaling: rank items by how often they're chosen best vs worst.

    Aggregate counting gives a population ranking and nothing else. The
    hierarchical engine pools utilities across respondents, so you also get
    per-respondent estimates (what a segmentation actually wants) and credible
    intervals.
    """
    dataset = load_maxdiff(data_path)

    if engine == "mcmc":
        from .maxdiff import fit_maxdiff

        result = fit_maxdiff(dataset, draws=draws, tune=tune)
    else:
        from .maxdiff import aggregate

        result = aggregate(dataset)

    if llm_backend:
        from .llm import enrich

        result.llm_narration = enrich(result, llm_backend)

    if json_output:
        click.echo(json.dumps(result.to_dict(), indent=2))
        return

    _render_maxdiff(result)


# --------------------------------------------------------------------------- #
# group entry point
# --------------------------------------------------------------------------- #
@click.group()
@click.version_option(package_name="hierarchical-bayes")
def cli() -> None:
    """Partial pooling for product research — segments and MaxDiff."""


cli.add_command(main, name="pool")
cli.add_command(maxdiff_command, name="maxdiff")


if __name__ == "__main__":  # pragma: no cover
    cli()
