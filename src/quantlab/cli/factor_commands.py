"""CLI commands for the `quantlab factor` subcommand group."""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantlab.factor_lab.factors import (
    compute_momentum_score,
    compute_trend_score,
    compute_volatility_score,
)
from quantlab.qdata.storage import DataStore
from quantlab.qdata.transforms import build_price_matrix
from quantlab.qdata.universe import load_universe

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


def _warn_missing_data(symbols: list[str], df: pl.DataFrame, layer: str) -> None:
    present = (
        set(df["symbol"].unique().to_list())
        if not df.is_empty() and "symbol" in df.columns
        else set()
    )
    missing = [s for s in symbols if s not in present]
    if missing:
        console.print(
            "[yellow]Missing ingested data for:[/yellow] "
            f"{', '.join(missing)}\n"
            f"[dim]Run: quantlab data ingest --symbols {','.join(missing)} "
            f"--source yahoo --layer {layer}[/dim]"
        )


def _filter_sort_runs(
    runs: list[dict],
    query: str | None,
    sort_by: str,
    descending: bool,
    limit: int,
) -> list[dict]:
    if query:
        terms = [term.strip().lower() for term in query.split(",") if term.strip()]
        runs = [
            run
            for run in runs
            if all(term in " ".join(str(v).lower() for v in run.values()) for term in terms)
        ]

    sort_key = {
        "date": "run_id",
        "universe": "universe",
        "factors": "factors",
        "horizons": "horizons",
    }.get(sort_by, "run_id")

    def key(run: dict) -> str | float:
        value = run.get(sort_key)
        if value is None:
            return -float("inf") if descending else float("inf")
        if isinstance(value, (int, float, str)):
            return value
        return str(value)

    return sorted(runs, key=key, reverse=descending)[:limit]


def _load_factor_price_matrix(universe: str, layer: str) -> tuple[object, pl.DataFrame]:
    u = load_universe(universe)
    symbols = list(dict.fromkeys(u.symbols + ([u.benchmark] if u.benchmark not in u.symbols else [])))
    console.print(f"[dim]Loading price data for {len(symbols)} assets in '{universe}'...[/dim]")
    store = DataStore()
    df = store.read_bars(layer=layer, dataset="bars", symbols=symbols)
    if df.is_empty():
        console.print(f"[red]No data found for universe {universe}.[/red]")
        console.print(
            f"[dim]Run: quantlab data ingest --universe {universe} "
            f"--source yahoo --layer {layer}[/dim]"
        )
        raise typer.Exit(1)
    _warn_missing_data(symbols, df, layer)
    price_col = "adjusted_close" if df["adjusted_close"].null_count() < len(df) * 0.5 else "close"
    price_matrix = build_price_matrix(df, price_col=price_col)
    cols = [c for c in symbols if c in price_matrix.columns]
    price_matrix = price_matrix.select(["timestamp"] + cols).with_columns([
        pl.col(c).forward_fill() for c in cols
    ]).drop_nulls()
    return u, price_matrix


@app.command("screen")
def screen_cmd(
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name from configs/universes/"),
    factor: str = typer.Option("momentum", "--factor", "-f", help="Factor to screen: momentum | low_vol | trend"),
    lookback: int = typer.Option(252, "--lookback", "-l", help="Lookback window in days"),
    top_k: int = typer.Option(10, "--top-k", "-k", help="Number of top assets to show"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
) -> None:
    """
    Screen assets in a universe by their current cross-sectional factor z-score.
    Helps discover which assets are currently ranking highest for a given factor.
    """
    u = load_universe(universe)
    
    console.print(f"[dim]Loading price data for {len(u.symbols)} assets in '{universe}'...[/dim]")
    store = DataStore()
    df = store.read_bars(layer=layer, dataset="bars", symbols=u.symbols)
    if df.is_empty():
        console.print(f"[red]No data found for universe {universe}.[/red]")
        console.print(
            f"[dim]Run: quantlab data ingest --universe {universe} "
            f"--source yahoo --layer {layer}[/dim]"
        )
        raise typer.Exit(1)
    _warn_missing_data(u.symbols, df, layer)

    price_matrix = build_price_matrix(df, price_col="adjusted_close")
    
    # Forward-fill and drop nulls
    cols = [c for c in u.symbols if c in price_matrix.columns]
    price_matrix = price_matrix.select(["timestamp"] + cols).with_columns([
        pl.col(c).forward_fill() for c in cols
    ]).drop_nulls()

    if len(price_matrix) < lookback:
        console.print(f"[red]Not enough data. Have {len(price_matrix)} bars, need {lookback}.[/red]")
        raise typer.Exit(1)

    if factor == "momentum":
        scores_df = compute_momentum_score(price_matrix, lookback=lookback)
    elif factor == "low_vol":
        scores_df = compute_volatility_score(price_matrix, lookback=lookback, invert=True)
    elif factor == "trend":
        scores_df = compute_trend_score(price_matrix, fast=50, slow=lookback)
    else:
        console.print(f"[red]Unknown factor '{factor}'[/red]")
        raise typer.Exit(1)

    # Get latest row
    latest = scores_df.row(-1)
    timestamp = latest[0]
    
    scores = {}
    for i, col in enumerate(cols):
        # latest[0] is timestamp, so scores are offset by 1
        scores[col] = latest[i + 1]

    # Sort by score descending
    valid_scores = {k: v for k, v in scores.items() if not np.isnan(v)}
    sorted_scores = sorted(valid_scores.items(), key=lambda x: x[1], reverse=True)

    console.print(Panel(
        f"[bold cyan]Factor Screen: {factor.upper()}[/bold cyan]\n"
        f"Universe: {universe}  |  Date: {str(timestamp)[:10]}  |  Lookback: {lookback}d",
        border_style="cyan"
    ))

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Asset")
    table.add_column("Z-Score", justify="right")

    for i, (sym, score) in enumerate(sorted_scores[:top_k], 1):
        color = "green" if score > 1 else "yellow" if score > 0 else "red"
        table.add_row(str(i), sym, f"[{color}]{score:+.2f}[/{color}]")

    console.print(table)


@app.command("composite")
def composite_cmd(
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name from configs/universes/"),
    top_k: int = typer.Option(10, "--top-k", "-k", help="Number of top assets to show"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
) -> None:
    """
    Screen assets using a multi-factor composite score (50% Momentum, 30% Low Vol, 20% Trend).
    """
    import polars as pl

    from quantlab.factor_lab.factors import combine_factors

    u = load_universe(universe)
    
    console.print(f"[dim]Loading price data for {len(u.symbols)} assets in '{universe}'...[/dim]")
    store = DataStore()
    df = store.read_bars(layer=layer, dataset="bars", symbols=u.symbols)
    if df.is_empty():
        console.print("[red]No data found.[/red]")
        console.print(
            f"[dim]Run: quantlab data ingest --universe {universe} "
            f"--source yahoo --layer {layer}[/dim]"
        )
        raise typer.Exit(1)
    _warn_missing_data(u.symbols, df, layer)

    price_matrix = build_price_matrix(df, price_col="adjusted_close")
    cols = [c for c in u.symbols if c in price_matrix.columns]
    price_matrix = price_matrix.select(["timestamp"] + cols).with_columns([
        pl.col(c).forward_fill() for c in cols
    ]).drop_nulls()

    console.print("[dim]Computing factors...[/dim]")
    mom_df = compute_momentum_score(price_matrix, lookback=252)
    vol_df = compute_volatility_score(price_matrix, lookback=60, invert=True)
    trend_df = compute_trend_score(price_matrix, fast=50, slow=200)

    composite_df = combine_factors([mom_df, vol_df, trend_df], [0.5, 0.3, 0.2])

    latest = composite_df.row(-1)
    timestamp = latest[0]
    
    scores = {cols[i]: latest[i + 1] for i in range(len(cols))}
    valid_scores = {k: v for k, v in scores.items() if not np.isnan(v)}
    sorted_scores = sorted(valid_scores.items(), key=lambda x: x[1], reverse=True)

    console.print(Panel(
        f"[bold cyan]Multi-Factor Composite Screen[/bold cyan]\n"
        f"Universe: {universe}  |  Date: {str(timestamp)[:10]}\n"
        f"[dim]Weights: 50% Momentum | 30% Low Volatility | 20% Trend[/dim]",
        border_style="cyan"
    ))

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Rank", justify="right", style="dim")
    table.add_column("Asset")
    table.add_column("Composite Z-Score", justify="right")

    for i, (sym, score) in enumerate(sorted_scores[:top_k], 1):
        color = "green" if score > 1 else "yellow" if score > 0 else "red"
        table.add_row(str(i), sym, f"[{color}]{score:+.2f}[/{color}]")

    console.print(table)


@app.command("research")
def research_cmd(
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name from configs/universes/"),
    factors: str = typer.Option("momentum,low_vol,trend", "--factors", help="Comma-separated factors"),
    horizons: str = typer.Option("21,63,126", "--horizons", help="Comma-separated forward-return horizons in days"),
    lookback: int = typer.Option(252, "--lookback", help="Default factor lookback in bars"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation"),
) -> None:
    """Run a professional factor research tear sheet."""

    from quantlab.factor_lab.library import default_factor_specs
    from quantlab.factor_lab.report import generate_factor_report
    from quantlab.factor_lab.research import run_factor_research
    from quantlab.factor_lab.run_manager import save_factor_research

    u, price_matrix = _load_factor_price_matrix(universe, layer)
    factor_names = [f.strip() for f in factors.split(",") if f.strip()]
    horizon_list = [int(h.strip()) for h in horizons.split(",") if h.strip()]
    specs = default_factor_specs(factor_names, lookback=lookback)

    console.print("[dim]Computing factor panels and forward returns...[/dim]")
    result = run_factor_research(
        price_matrix,
        specs,
        universe=universe,
        horizons=horizon_list,
        benchmark=u.benchmark if u.benchmark in price_matrix.columns else None,
    )
    run_path = save_factor_research(result)
    console.print(f"[dim]Factor run saved to:[/dim] [cyan]{run_path}[/cyan]")

    summary_rows = []
    for ev in result.evaluations:
        summary_rows.append({"factor": ev.factor_name, "horizon": ev.horizon, **ev.metrics})
    summary = pl.DataFrame(summary_rows)
    if not summary.is_empty():
        table = Table(show_header=True, header_style="bold cyan")
        table.add_column("Factor")
        table.add_column("Horizon", justify="right")
        table.add_column("Rank IC", justify="right")
        table.add_column("ICIR", justify="right")
        table.add_column("Spread Sharpe", justify="right")
        table.add_column("Turnover", justify="right")
        for row in summary.sort("icir", descending=True).head(12).iter_rows(named=True):
            table.add_row(
                str(row["factor"]),
                f"{int(row['horizon'])}d",
                f"{row['mean_rank_ic']:+.4f}",
                f"{row['icir']:+.3f}",
                f"{row['spread_sharpe']:+.3f}",
                f"{row['turnover'] * 100:.1f}%",
            )
        console.print(table)

    if not no_report:
        report_path = generate_factor_report(run_path)
        console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")


@app.command("optimize")
def optimize_cmd(
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name from configs/universes/"),
    factors: str = typer.Option("momentum,low_vol,trend", "--factors", help="Comma-separated factors"),
    horizons: str = typer.Option("21,63,126", "--horizons", help="Comma-separated forward-return horizons in days"),
    objective: str = typer.Option("robust", "--objective", help="Optimization objective: robust"),
    walk_forward: str = typer.Option("756:252", "--walk-forward", help="Train:test windows in bars"),
    lookback: int = typer.Option(252, "--lookback", help="Default factor lookback in bars"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation"),
) -> None:
    """Optimize factor weights with walk-forward robust scoring."""

    from quantlab.factor_lab.library import default_factor_specs
    from quantlab.factor_lab.optimizer import optimize_factor_weights
    from quantlab.factor_lab.report import generate_factor_report
    from quantlab.factor_lab.research import run_factor_research
    from quantlab.factor_lab.run_manager import save_factor_optimization

    u, price_matrix = _load_factor_price_matrix(universe, layer)
    factor_names = [f.strip() for f in factors.split(",") if f.strip()]
    horizon_list = [int(h.strip()) for h in horizons.split(",") if h.strip()]
    train_window, test_window = [int(x) for x in walk_forward.split(":", 1)]
    specs = default_factor_specs(factor_names, lookback=lookback)

    console.print("[dim]Running factor research...[/dim]")
    research = run_factor_research(
        price_matrix,
        specs,
        universe=universe,
        horizons=horizon_list,
        benchmark=u.benchmark if u.benchmark in price_matrix.columns else None,
    )
    console.print("[dim]Optimizing robust factor weights...[/dim]")
    optimization = optimize_factor_weights(
        research.panels,
        price_matrix,
        horizons=horizon_list,
        train_window=train_window,
        test_window=test_window,
        objective=objective,
    )
    run_path = save_factor_optimization(research, optimization)

    console.print(Panel("[bold cyan]Optimized Factor Weights[/bold cyan]", border_style="cyan"))
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Factor")
    table.add_column("Weight", justify="right")
    table.add_column("Robust Score", justify="right")
    for factor, weight in sorted(optimization.weights.items(), key=lambda x: x[1], reverse=True):
        table.add_row(factor, f"{weight * 100:.2f}%", f"{optimization.factor_scores.get(factor, 0):.3f}")
    console.print(table)
    console.print(f"[dim]Weights artifact:[/dim] [cyan]{run_path / 'factor_weights.json'}[/cyan]")

    if not no_report:
        report_path = generate_factor_report(run_path)
        console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")


@app.command("runs")
def runs_cmd(
    limit: int = typer.Option(50, "--limit", "-n", help="Maximum runs to show"),
    query: str | None = typer.Option(
        None,
        "--filter",
        "-f",
        help="Comma-separated filters across run id, universe, factors, horizons",
    ),
    sort_by: str = typer.Option(
        "date",
        "--sort",
        help="date | universe | factors | horizons",
    ),
    ascending: bool = typer.Option(False, "--asc", help="Sort ascending"),
) -> None:
    """List saved factor research and optimization runs."""
    from quantlab.factor_lab.run_manager import list_factor_runs

    all_runs = list_factor_runs()
    runs = _filter_sort_runs(all_runs, query, sort_by, not ascending, limit)
    if not runs:
        console.print("[yellow]No factor runs found.[/yellow]")
        return

    table = Table(title="Saved Factor Runs", header_style="bold cyan")
    table.add_column("Run ID", style="cyan", max_width=50)
    table.add_column("Universe")
    table.add_column("Factors", max_width=28)
    table.add_column("Horizons")
    table.add_column("Report", justify="center")
    for run in runs:
        table.add_row(
            run["run_id"],
            str(run.get("universe", "")),
            str(run.get("factors", "")),
            str(run.get("horizons", "")),
            "yes" if run.get("has_report") else "no",
        )
    console.print(table)

    if len(all_runs) > limit:
        console.print(f"[dim]Showing {len(runs)} of {len(all_runs)} runs.[/dim]")


@app.command("report")
def report_cmd(
    run: str = typer.Option(..., "--run", help="Factor run id, partial id, or run directory"),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report in a browser"),
) -> None:
    """Generate or reopen a saved factor tear sheet."""
    import webbrowser

    from quantlab.factor_lab.report import generate_factor_report
    from quantlab.factor_lab.run_manager import resolve_factor_run

    run_path = resolve_factor_run(run)
    report_path = run_path / "report.html"
    if not report_path.exists():
        report_path = generate_factor_report(run_path)
    console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
    console.print(f"[dim]Open with:[/dim]  open {report_path}")
    if open_report:
        webbrowser.open(report_path.resolve().as_uri())
