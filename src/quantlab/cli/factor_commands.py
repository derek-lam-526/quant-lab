"""CLI commands for the `quantlab factor` subcommand group."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import typer
import yaml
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


def _parse_csv(value: str | list[str] | tuple[str, ...] | None, default: list[str]) -> list[str]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _parse_int_csv(value: str | list[int] | tuple[int, ...] | None, default: list[int]) -> list[int]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(v.strip()) for v in str(value).split(",") if v.strip()]


def _load_run_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise typer.BadParameter("factor run config must be a YAML mapping")
    factor_cfg = payload.get("factor", payload)
    if not isinstance(factor_cfg, dict):
        raise typer.BadParameter("factor run config must be a YAML mapping")
    return factor_cfg


def _cfg_preprocessing(config: dict[str, Any]) -> dict[str, Any]:
    preprocessing = config.get("preprocessing", {})
    return preprocessing if isinstance(preprocessing, dict) else {}


def _build_specs(
    factor_names: list[str],
    *,
    lookback: int,
    winsorize_pct: float,
    zscore_method: str,
) -> list[object]:
    from quantlab.factor_lab.library import default_factor_specs

    return [
        replace(spec, winsorize_pct=winsorize_pct, zscore_method=zscore_method)
        for spec in default_factor_specs(factor_names, lookback=lookback)
    ]


def _print_factor_summary(result: object) -> None:
    summary_rows = []
    for ev in result.evaluations:
        summary_rows.append({"factor": ev.factor_name, "horizon": ev.horizon, **ev.metrics})
    summary = pl.DataFrame(summary_rows)
    if summary.is_empty():
        return

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Factor")
    table.add_column("Horizon", justify="right")
    table.add_column("Rank IC", justify="right")
    table.add_column("ICIR", justify="right")
    table.add_column("Spread Sharpe", justify="right")
    table.add_column("Net Spread", justify="right")
    table.add_column("Turnover", justify="right")
    for row in summary.sort("icir", descending=True).head(12).iter_rows(named=True):
        table.add_row(
            str(row["factor"]),
            f"{int(row['horizon'])}d",
            f"{row['mean_rank_ic']:+.4f}",
            f"{row['icir']:+.3f}",
            f"{row['spread_sharpe']:+.3f}",
            f"{row.get('cost_adjusted_spread_return', 0.0) * 100:+.3f}%",
            f"{row['turnover'] * 100:.1f}%",
        )
    console.print(table)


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


@app.command("run")
def run_cmd(
    config: Path | None = typer.Option(None, "--config", "-c", help="YAML config for a factor run"),
    universe: str | None = typer.Option(None, "--universe", "-u", help="Universe name from configs/universes/"),
    factors: str | None = typer.Option(None, "--factors", help="Comma-separated factors"),
    horizons: str | None = typer.Option(None, "--horizons", help="Comma-separated forward-return horizons in days"),
    lookback: int | None = typer.Option(None, "--lookback", help="Default factor lookback in bars"),
    quantiles: int | None = typer.Option(None, "--quantiles", help="Number of factor score buckets to evaluate"),
    winsorize_pct: float | None = typer.Option(None, "--winsorize-pct", help="Cross-sectional winsorization tail fraction"),
    zscore_method: str | None = typer.Option(None, "--zscore-method", help="standard | rank"),
    cost_bps: float | None = typer.Option(None, "--cost-bps", help="Turnover cost in basis points for net spread metrics"),
    optimize: bool = typer.Option(False, "--optimize", help="Also optimize robust factor weights"),
    objective: str | None = typer.Option(None, "--objective", help="Optimization objective: robust"),
    walk_forward: str | None = typer.Option(None, "--walk-forward", help="Train:test windows in bars"),
    layer: str | None = typer.Option(None, "--layer", help="Data lake layer to read from"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report and notebook generation"),
) -> None:
    """Unified factor research entry point with optional YAML configuration."""

    from quantlab.factor_lab.optimizer import optimize_factor_weights
    from quantlab.factor_lab.report import generate_factor_report
    from quantlab.factor_lab.research import run_factor_research
    from quantlab.factor_lab.run_manager import save_factor_optimization, save_factor_research

    cfg = _load_run_config(config)
    preprocessing = _cfg_preprocessing(cfg)
    universe_name = universe or cfg.get("universe")
    if not universe_name:
        raise typer.BadParameter("universe is required via --universe or --config")

    factor_names = _parse_csv(factors if factors is not None else cfg.get("factors"), ["momentum", "low_vol", "trend"])
    horizon_list = _parse_int_csv(horizons if horizons is not None else cfg.get("horizons"), [21, 63, 126])
    lookback_value = int(lookback if lookback is not None else cfg.get("lookback", 252))
    quantiles_value = int(quantiles if quantiles is not None else cfg.get("quantiles", 5))
    winsor_value = float(
        winsorize_pct
        if winsorize_pct is not None
        else preprocessing.get("winsorize_pct", cfg.get("winsorize_pct", 0.01))
    )
    zscore_value = str(
        zscore_method
        if zscore_method is not None
        else preprocessing.get("zscore_method", cfg.get("zscore_method", "standard"))
    )
    cost_value = float(cost_bps if cost_bps is not None else cfg.get("cost_bps", 0.0))
    layer_value = str(layer or cfg.get("layer", "bronze"))
    objective_value = str(objective or cfg.get("objective", "robust"))
    walk_forward_value = str(walk_forward or cfg.get("walk_forward", "756:252"))
    optimize_value = bool(optimize or cfg.get("optimize", False))
    report_value = not bool(no_report or cfg.get("no_report", False) or cfg.get("report") is False)

    u, price_matrix = _load_factor_price_matrix(str(universe_name), layer_value)
    specs = _build_specs(
        factor_names,
        lookback=lookback_value,
        winsorize_pct=winsor_value,
        zscore_method=zscore_value,
    )

    console.print("[dim]Running unified factor workflow...[/dim]")
    research = run_factor_research(
        price_matrix,
        specs,
        universe=str(universe_name),
        horizons=horizon_list,
        benchmark=u.benchmark if u.benchmark in price_matrix.columns else None,
        quantiles=quantiles_value,
        cost_bps=cost_value,
    )

    if optimize_value:
        train_window, test_window = [int(x) for x in walk_forward_value.split(":", 1)]
        console.print("[dim]Optimizing robust factor weights...[/dim]")
        optimization = optimize_factor_weights(
            research.panels,
            price_matrix,
            horizons=horizon_list,
            train_window=train_window,
            test_window=test_window,
            objective=objective_value,
            quantiles=quantiles_value,
            cost_bps=cost_value,
        )
        run_path = save_factor_optimization(research, optimization)
        console.print(f"[dim]Weights artifact:[/dim] [cyan]{run_path / 'factor_weights.json'}[/cyan]")
    else:
        run_path = save_factor_research(research)

    console.print(f"[dim]Factor run saved to:[/dim] [cyan]{run_path}[/cyan]")
    _print_factor_summary(research)
    if report_value:
        report_path = generate_factor_report(run_path)
        console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
        console.print(f"[dim]Notebook:[/dim] [cyan]{run_path / 'factor_research.ipynb'}[/cyan]")


@app.command("research")
def research_cmd(
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name from configs/universes/"),
    factors: str = typer.Option("momentum,low_vol,trend", "--factors", help="Comma-separated factors"),
    horizons: str = typer.Option("21,63,126", "--horizons", help="Comma-separated forward-return horizons in days"),
    lookback: int = typer.Option(252, "--lookback", help="Default factor lookback in bars"),
    quantiles: int = typer.Option(5, "--quantiles", help="Number of factor score buckets to evaluate"),
    winsorize_pct: float = typer.Option(0.01, "--winsorize-pct", help="Cross-sectional winsorization tail fraction"),
    zscore_method: str = typer.Option("standard", "--zscore-method", help="standard | rank"),
    cost_bps: float = typer.Option(0.0, "--cost-bps", help="Turnover cost in basis points for net spread metrics"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation"),
) -> None:
    """Run a professional factor research tear sheet."""

    from quantlab.factor_lab.report import generate_factor_report
    from quantlab.factor_lab.research import run_factor_research
    from quantlab.factor_lab.run_manager import save_factor_research

    u, price_matrix = _load_factor_price_matrix(universe, layer)
    factor_names = _parse_csv(factors, ["momentum", "low_vol", "trend"])
    horizon_list = _parse_int_csv(horizons, [21, 63, 126])
    specs = _build_specs(
        factor_names,
        lookback=lookback,
        winsorize_pct=winsorize_pct,
        zscore_method=zscore_method,
    )

    console.print("[dim]Computing factor panels and forward returns...[/dim]")
    result = run_factor_research(
        price_matrix,
        specs,
        universe=universe,
        horizons=horizon_list,
        benchmark=u.benchmark if u.benchmark in price_matrix.columns else None,
        quantiles=quantiles,
        cost_bps=cost_bps,
    )
    run_path = save_factor_research(result)
    console.print(f"[dim]Factor run saved to:[/dim] [cyan]{run_path}[/cyan]")
    _print_factor_summary(result)

    if not no_report:
        report_path = generate_factor_report(run_path)
        console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
        console.print(f"[dim]Notebook:[/dim] [cyan]{run_path / 'factor_research.ipynb'}[/cyan]")


@app.command("optimize")
def optimize_cmd(
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name from configs/universes/"),
    factors: str = typer.Option("momentum,low_vol,trend", "--factors", help="Comma-separated factors"),
    horizons: str = typer.Option("21,63,126", "--horizons", help="Comma-separated forward-return horizons in days"),
    objective: str = typer.Option("robust", "--objective", help="Optimization objective: robust"),
    walk_forward: str = typer.Option("756:252", "--walk-forward", help="Train:test windows in bars"),
    lookback: int = typer.Option(252, "--lookback", help="Default factor lookback in bars"),
    quantiles: int = typer.Option(5, "--quantiles", help="Number of factor score buckets to evaluate"),
    winsorize_pct: float = typer.Option(0.01, "--winsorize-pct", help="Cross-sectional winsorization tail fraction"),
    zscore_method: str = typer.Option("standard", "--zscore-method", help="standard | rank"),
    cost_bps: float = typer.Option(0.0, "--cost-bps", help="Turnover cost in basis points for net spread metrics"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation"),
) -> None:
    """Optimize factor weights with walk-forward robust scoring."""

    from quantlab.factor_lab.optimizer import optimize_factor_weights
    from quantlab.factor_lab.report import generate_factor_report
    from quantlab.factor_lab.research import run_factor_research
    from quantlab.factor_lab.run_manager import save_factor_optimization

    u, price_matrix = _load_factor_price_matrix(universe, layer)
    factor_names = _parse_csv(factors, ["momentum", "low_vol", "trend"])
    horizon_list = _parse_int_csv(horizons, [21, 63, 126])
    train_window, test_window = [int(x) for x in walk_forward.split(":", 1)]
    specs = _build_specs(
        factor_names,
        lookback=lookback,
        winsorize_pct=winsorize_pct,
        zscore_method=zscore_method,
    )

    console.print("[dim]Running factor research...[/dim]")
    research = run_factor_research(
        price_matrix,
        specs,
        universe=universe,
        horizons=horizon_list,
        benchmark=u.benchmark if u.benchmark in price_matrix.columns else None,
        quantiles=quantiles,
        cost_bps=cost_bps,
    )
    console.print("[dim]Optimizing robust factor weights...[/dim]")
    optimization = optimize_factor_weights(
        research.panels,
        price_matrix,
        horizons=horizon_list,
        train_window=train_window,
        test_window=test_window,
        objective=objective,
        quantiles=quantiles,
        cost_bps=cost_bps,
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
        console.print(f"[dim]Notebook:[/dim] [cyan]{run_path / 'factor_research.ipynb'}[/cyan]")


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
    table.add_column("Short ID", style="cyan", no_wrap=True)
    table.add_column("Run ID", style="cyan", max_width=50)
    table.add_column("Universe")
    table.add_column("Factors", max_width=28)
    table.add_column("Horizons")
    table.add_column("Report", justify="center")
    for run in runs:
        table.add_row(
            str(run.get("short_id", "")),
            run["run_id"],
            str(run.get("universe", "")),
            str(run.get("factors", "")),
            str(run.get("horizons", "")),
            "yes" if run.get("has_report") else "no",
        )
    console.print(table)

    if len(all_runs) > limit:
        console.print(f"[dim]Showing {len(runs)} of {len(all_runs)} runs.[/dim]")


@app.command("constituents")
def constituents_cmd(
    run: str = typer.Option(..., "--run", help="Factor run id, partial id, or run directory"),
    factor: str | None = typer.Option(None, "--factor", help="Factor name to inspect"),
    date: str = typer.Option("latest", "--date", help="latest or YYYY-MM-DD"),
    quantile: str = typer.Option("top", "--quantile", help="top | bottom | all | explicit number"),
    limit: int = typer.Option(25, "--limit", "-n", help="Maximum rows to show"),
) -> None:
    """Inspect saved factor quantile constituents for a research run."""

    from quantlab.factor_lab.run_manager import resolve_factor_run

    run_path = resolve_factor_run(run)
    const_dir = run_path / "constituents"
    paths = sorted(const_dir.glob("*_constituents.parquet")) if const_dir.exists() else []
    if factor:
        paths = [path for path in paths if path.name == f"{factor}_constituents.parquet"]
    if not paths:
        console.print("[yellow]No factor constituent diagnostics saved for this run.[/yellow]")
        return

    data = pl.concat([pl.read_parquet(path) for path in paths], how="diagonal")
    if data.is_empty():
        console.print("[yellow]No factor constituent diagnostics saved for this run.[/yellow]")
        return

    if date == "latest":
        selected_ts = data["timestamp"].max()
        data = data.filter(pl.col("timestamp") == selected_ts)
    else:
        data = data.filter(pl.col("timestamp").dt.strftime("%Y-%m-%d") == date)
    if data.is_empty():
        console.print(f"[yellow]No constituents found for date '{date}'.[/yellow]")
        return

    if quantile == "top":
        data = data.filter(pl.col("quantile") == pl.col("quantile").max())
    elif quantile == "bottom":
        data = data.filter(pl.col("quantile") == pl.col("quantile").min())
    elif quantile != "all":
        try:
            data = data.filter(pl.col("quantile") == int(quantile))
        except ValueError:
            console.print("[red]--quantile must be top, bottom, all, or an integer.[/red]")
            raise typer.Exit(1)

    data = data.sort(["factor", "rank"]).head(limit)
    table = Table(title=f"Factor Constituents: {run_path.name}", header_style="bold cyan")
    table.add_column("Date")
    table.add_column("Factor")
    table.add_column("Asset")
    table.add_column("Rank", justify="right")
    table.add_column("Quantile", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Percentile", justify="right")
    forward_cols = [c for c in data.columns if c.endswith("D")]
    for col in forward_cols[:3]:
        table.add_column(col, justify="right")
    for row in data.to_dicts():
        table.add_row(
            str(row["timestamp"])[:10],
            str(row["factor"]),
            str(row["asset"]),
            str(row["rank"]),
            f"Q{row['quantile']}",
            f"{float(row['score']):+.3f}",
            f"{float(row['percentile']) * 100:.1f}%",
            *[
                "n/a" if row.get(col) is None else f"{float(row[col]) * 100:+.2f}%"
                for col in forward_cols[:3]
            ],
        )
    console.print(table)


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
