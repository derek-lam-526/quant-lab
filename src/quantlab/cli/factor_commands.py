"""CLI commands for the `quantlab factor` subcommand group."""

from __future__ import annotations

import logging
from typing import Optional

import typer
import polars as pl
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantlab.qdata.storage import DataStore
from quantlab.qdata.universe import load_universe
from quantlab.qdata.transforms import build_price_matrix
from quantlab.factor_lab.factors import (
    compute_momentum_score,
    compute_volatility_score,
    compute_trend_score,
)

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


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
        raise typer.Exit(1)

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
    import numpy as np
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
    from quantlab.factor_lab.factors import combine_factors
    import polars as pl
    import numpy as np

    u = load_universe(universe)
    
    console.print(f"[dim]Loading price data for {len(u.symbols)} assets in '{universe}'...[/dim]")
    store = DataStore()
    df = store.read_bars(layer=layer, dataset="bars", symbols=u.symbols)
    if df.is_empty():
        console.print(f"[red]No data found.[/red]")
        raise typer.Exit(1)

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
