"""CLI commands for the `quantlab risk` subcommand group."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
import numpy as np
import polars as pl
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantlab.risk_lab.monte_carlo import (
    simulate_bootstrap,
    simulate_permutation,
    simulate_parametric,
    simulate_gaussian_copula,
    evaluate_paths,
)

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


@app.command("montecarlo")
def montecarlo_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved backtest run in runs/"),
    method: str = typer.Option("permutation", "--method", "-m", 
        help="Simulation method: permutation | bootstrap | block_bootstrap | normal | t | copula"),
    sims: int = typer.Option(1000, "--sims", "-n", help="Number of Monte Carlo simulations"),
) -> None:
    """
    Run Monte Carlo simulations on a saved portfolio backtest.
    """
    run_path = Path("runs") / run_id
    if not run_path.exists():
        console.print(f"[red]Run not found:[/red] {run_path}")
        raise typer.Exit(1)
        
    # Load historical portfolio returns
    ret_path = run_path / "returns.parquet"
    if not ret_path.exists():
        console.print(f"[red]Returns data missing in run:[/red] {run_path}")
        raise typer.Exit(1)
        
    returns_df = pl.read_parquet(ret_path)
    hist_returns = returns_df["daily_return"].drop_nulls().to_numpy()
    
    console.print(f"[dim]Loaded {len(hist_returns)} days of historical returns for run '{run_id}'.[/dim]")
    console.print(f"[cyan]Running {sims:,} '{method}' Monte Carlo simulations...[/cyan]")
    
    # Generate simulations
    if method == "permutation":
        simulated_returns = simulate_permutation(hist_returns, sims)
    elif method == "bootstrap":
        simulated_returns = simulate_bootstrap(hist_returns, sims, block_size=1)
    elif method == "block_bootstrap":
        simulated_returns = simulate_bootstrap(hist_returns, sims, block_size=20)
    elif method in ("normal", "t"):
        simulated_returns = simulate_parametric(hist_returns, sims, distribution=method)
    elif method == "copula":
        # Copula requires multivariate asset returns.
        console.print("[dim]Copula requires multivariate data. Loading symbols from weights...[/dim]")
        
        # Get latest weights and symbols
        weights_df = pl.read_parquet(run_path / "weights.parquet")
        latest_weights = weights_df.filter(pl.col("timestamp") == weights_df["timestamp"].max())
        symbols = weights_df["symbol"].unique().to_list()
            
        from quantlab.qdata.storage import DataStore
        from quantlab.qdata.transforms import build_price_matrix
        store = DataStore()
        
        # We just need the raw asset returns for the period
        df = store.read_bars(layer="bronze", dataset="bars", symbols=symbols)
        pm = build_price_matrix(df, price_col="adjusted_close")
        cols = [c for c in symbols if c in pm.columns]
        
        # Calculate daily asset returns
        pm = pm.with_columns([pl.col(c).forward_fill() for c in cols]).drop_nulls()
        asset_ret_df = pm.select([pl.col(c).pct_change() for c in cols]).drop_nulls()
        asset_returns = asset_ret_df.to_numpy().astype(float)
        
        console.print(f"[dim]Simulating Gaussian Copula for {len(cols)} assets...[/dim]")
        multivariate_sims = simulate_gaussian_copula(asset_returns, sims)
        
        w_dict = dict(zip(latest_weights["symbol"], latest_weights["weight"]))
        w_arr = np.array([w_dict.get(c, 0.0) for c in cols])
        
        # Dot product across the simulated paths
        # multivariate_sims is (sims, T, N) -> (sims, T)
        simulated_returns = np.sum(multivariate_sims * w_arr, axis=2)
    else:
        console.print(f"[red]Unknown method:[/red] {method}")
        raise typer.Exit(1)
        
    # Evaluate
    res = evaluate_paths(simulated_returns, initial_capital=100_000)
    
    console.print(Panel(
        f"[bold cyan]Monte Carlo Results ({method})[/bold cyan]\n"
        f"Simulations: {sims:,}  |  Duration: {len(hist_returns)} days",
        border_style="cyan"
    ))
    
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    
    table.add_row("Median Terminal Wealth", f"${res['median_terminal_wealth']:,.2f}")
    table.add_row("Mean Terminal Wealth", f"${res['mean_terminal_wealth']:,.2f}")
    table.add_row("5th Percentile Wealth", f"[red]${res['percentile_5_terminal_wealth']:,.2f}[/red]")
    table.add_row("95th Percentile Wealth", f"[green]${res['percentile_95_terminal_wealth']:,.2f}[/green]")
    table.add_row("Probability of Loss", f"{res['prob_loss']*100:.1f}%")
    table.add_row("Median Max Drawdown", f"{res['median_max_drawdown']*100:.1f}%")
    table.add_row("5th Percentile Max Drawdown", f"[red]{res['percentile_5_max_drawdown']*100:.1f}%[/red]")
    
    console.print(table)
    
    # Save results to the run folder
    np.save(run_path / f"mc_{method}_paths.npy", res["equity_paths"])
    console.print(f"\n[dim]Saved simulated equity paths to {run_path}/mc_{method}_paths.npy[/dim]")


@app.command("stress")
def stress_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved backtest run in runs/"),
    scenario: str = typer.Option("gfc", "--scenario", "-s", help="Scenario: gfc | covid | dot_com | black_monday | euro_debt | rate_shock | synthetic"),
    shock_pct: float = typer.Option(-0.20, "--shock", help="Synthetic shock size (e.g. -0.20)"),
) -> None:
    """Run a stress test scenario on the historical portfolio equity curve."""
    run_path = Path("runs") / run_id
    eq_path = run_path / "equity_curve.parquet"
    if not eq_path.exists():
        console.print(f"[red]Equity curve missing in run:[/red] {run_path}")
        raise typer.Exit(1)
        
    eq_df = pl.read_parquet(eq_path)
    
    if scenario == "synthetic":
        from quantlab.risk_lab.scenarios import generate_synthetic_shock
        ret_path = run_path / "returns.parquet"
        returns_df = pl.read_parquet(ret_path)
        hist_returns = returns_df["daily_return"].drop_nulls()
        
        console.print(f"[cyan]Applying Synthetic Shock ({shock_pct*100:.1f}%) with 60-day recovery...[/cyan]")
        shocked_ret = generate_synthetic_shock(hist_returns, shock_pct=shock_pct)
        # Convert to equity
        shock_eq = 100_000 * np.cumprod(1 + shocked_ret.to_numpy())
        max_dd = float(np.min((shock_eq - np.maximum.accumulate(shock_eq)) / np.maximum.accumulate(shock_eq)))
        
        console.print(f"Max Drawdown during Synthetic Shock: [red]{max_dd*100:.1f}%[/red]")
        return
        
    from quantlab.risk_lab.scenarios import apply_historical_scenario, HISTORICAL_SCENARIOS
    if scenario not in HISTORICAL_SCENARIOS:
        console.print(f"[red]Unknown historical scenario:[/red] {scenario}")
        raise typer.Exit(1)
        
    scen = HISTORICAL_SCENARIOS[scenario]
    console.print(f"[cyan]Running Historical Stress Test: {scen.name}[/cyan]")
    console.print(f"[dim]{scen.start_date} to {scen.end_date} | {scen.description}[/dim]")
    
    res_df = apply_historical_scenario(eq_df, scenario)
    if res_df is None or len(res_df) == 0:
        console.print("[yellow]Portfolio history does not overlap with this scenario.[/yellow]")
        return
        
    eq_vals = res_df["portfolio_value"].to_numpy()
    bench_vals = res_df["benchmark_value"].to_numpy()
    
    port_ret = eq_vals[-1] - 1.0
    bench_ret = bench_vals[-1] - 1.0
    
    port_dd = np.min((eq_vals - np.maximum.accumulate(eq_vals)) / np.maximum.accumulate(eq_vals))
    bench_dd = np.min((bench_vals - np.maximum.accumulate(bench_vals)) / np.maximum.accumulate(bench_vals))
    
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Strategy", justify="right")
    table.add_column("Benchmark", justify="right")
    
    table.add_row(
        "Total Return", 
        f"[{'green' if port_ret>0 else 'red'}]{port_ret*100:+.1f}%[/]",
        f"[{'green' if bench_ret>0 else 'red'}]{bench_ret*100:+.1f}%[/]"
    )
    table.add_row(
        "Max Drawdown", 
        f"[red]{port_dd*100:.1f}%[/red]",
        f"[red]{bench_dd*100:.1f}%[/red]"
    )
    console.print(table)


@app.command("regime")
def regime_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved backtest run in runs/"),
    sims: int = typer.Option(1000, "--sims", "-n", help="Number of Monte Carlo simulations"),
    duration: int = typer.Option(252, "--duration", "-d", help="Simulation duration in days"),
) -> None:
    """Run a Markov Regime-Switching Monte Carlo simulation."""
    run_path = Path("runs") / run_id
    ret_path = run_path / "returns.parquet"
    if not ret_path.exists():
        console.print(f"[red]Returns data missing in run:[/red] {run_path}")
        raise typer.Exit(1)
        
    returns_df = pl.read_parquet(ret_path)
    hist_returns = returns_df["daily_return"].drop_nulls().to_numpy()
    bench_returns = returns_df["benchmark_return"].drop_nulls().to_numpy()
    
    # Split historical returns into 'bull' and 'bear' based on benchmark simple moving average
    import pandas as pd
    b_series = pd.Series(bench_returns)
    b_prices = (1 + b_series).cumprod()
    sma = b_prices.rolling(200).mean()
    
    # align returns
    is_bull = b_prices >= sma
    is_bull = is_bull.fillna(True).to_numpy()
    
    returns_bull = hist_returns[is_bull]
    returns_bear = hist_returns[~is_bull]
    
    if len(returns_bear) < 10:
        console.print("[yellow]Not enough bear market history. Cannot simulate regime switching.[/yellow]")
        raise typer.Exit(1)
        
    from quantlab.risk_lab.regime_sim import simulate_regime_switching
    console.print(f"[cyan]Running {sims:,} Regime-Switching Monte Carlo simulations ({duration} days)...[/cyan]")
    
    simulated_returns = simulate_regime_switching(
        returns_bull, returns_bear, 
        n_sims=sims, T=duration,
        p_bull_bull=0.98, # stays in bull 98% of days
        p_bear_bear=0.95  # stays in bear 95% of days
    )
    
    from quantlab.risk_lab.monte_carlo import evaluate_paths
    res = evaluate_paths(simulated_returns, initial_capital=100_000)
    
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Median Terminal Wealth", f"${res['median_terminal_wealth']:,.2f}")
    table.add_row("5th Percentile Wealth", f"[red]${res['percentile_5_terminal_wealth']:,.2f}[/red]")
    table.add_row("Median Max Drawdown", f"{res['median_max_drawdown']*100:.1f}%")
    table.add_row("5th Percentile Max Drawdown", f"[red]{res['percentile_5_max_drawdown']*100:.1f}%[/red]")
    
    console.print(table)
