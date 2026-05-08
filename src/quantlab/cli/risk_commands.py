"""CLI commands for the `quantlab risk` subcommand group."""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from quantlab.portfolio_lab.run_manager import resolve_run_path
from quantlab.risk_lab.engine import RiskSimulationConfig, run_risk_simulation
from quantlab.risk_lab.monte_carlo import (
    evaluate_paths,
    simulate_bootstrap,
    simulate_gaussian_copula,
    simulate_parametric,
    simulate_permutation,
)
from quantlab.risk_lab.registry import risk_method_names
from quantlab.risk_lab.report import generate_risk_report

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()
RISK_METHOD_HELP = f"Simulation method: {' | '.join(risk_method_names())}"


@app.command("simulate")
def simulate_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved portfolio run"),
    method: str = typer.Option(
        "stationary_bootstrap",
        "--method",
        "-m",
        help=RISK_METHOD_HELP,
    ),
    mode: str = typer.Option("auto", "--mode", help="auto | replay | returns"),
    sims: int = typer.Option(1000, "--sims", "-n", help="Number of simulations"),
    seed: int | None = typer.Option(None, "--seed", help="Random seed for reproducible runs"),
    block_size: int = typer.Option(20, "--block-size", help="Bootstrap average/block size"),
    sample_paths: int = typer.Option(
        20, "--sample-paths", help="Number of paths to save in sample artifact"
    ),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML risk report generation"),
) -> None:
    """Run professional risk simulation with replay when saved run metadata allows it."""
    if mode not in {"auto", "replay", "returns"}:
        console.print("[red]Invalid --mode:[/red] choose auto, replay, or returns")
        raise typer.Exit(1)
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Running risk simulation...", total=sims)

            def update_progress(done: int, total: int) -> None:
                progress.update(task, completed=done, total=total)

            result = run_risk_simulation(
                RiskSimulationConfig(
                    run_id=run_id,
                    method=method,
                    mode=mode,  # type: ignore[arg-type]
                    n_sims=sims,
                    seed=seed,
                    block_size=block_size,
                    sample_paths=sample_paths,
                    progress_callback=update_progress,
                )
            )
            progress.update(task, completed=sims)
    except Exception as exc:
        console.print(f"[red]Risk simulation failed:[/red] {exc}")
        raise typer.Exit(1) from exc

    s = result.summary
    warnings = result.calibration.get("warnings", [])
    console.print(
        Panel(
            f"[bold cyan]Risk Simulation[/bold cyan]\n"
            f"Mode: {result.mode}  |  Method: {result.method}  |  "
            f"Simulations: {s['simulations']:,}",
            border_style="cyan",
        )
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Initial Wealth", f"${s['initial_wealth']:,.2f}")
    table.add_row("Median Terminal Wealth", f"${s['median_terminal_wealth']:,.2f}")
    table.add_row("5th Percentile Wealth", f"[red]${s['percentile_5_terminal_wealth']:,.2f}[/red]")
    table.add_row("1st Percentile Wealth", f"[red]${s['percentile_1_terminal_wealth']:,.2f}[/red]")
    table.add_row(
        "Expected Shortfall Wealth", f"[red]${s['expected_shortfall_terminal_wealth']:,.2f}[/red]"
    )
    table.add_row("Probability of Loss", f"{s['prob_loss'] * 100:.1f}%")
    table.add_row("Median Max Drawdown", f"{s['median_max_drawdown_pct']:.1f}%")
    table.add_row(
        "5th Percentile Max Drawdown", f"[red]{s['percentile_5_max_drawdown_pct']:.1f}%[/red]"
    )
    table.add_row("P(Max DD <= -20%)", f"{s['prob_drawdown_20'] * 100:.1f}%")
    table.add_row("Median CVaR 95%", f"{s['median_cvar_95_pct']:.2f}%")
    table.add_row("Median Turnover", f"{s['median_turnover_pct']:.2f}%")
    table.add_row("Median Rebalance Cost", f"{s['median_rebalance_cost_pct']:.3f}%")
    console.print(table)

    if warnings:
        warn_table = Table(title="Calibration Warnings", show_header=False)
        warn_table.add_column("Warning")
        for warning in warnings:
            warn_table.add_row(str(warning))
        console.print(warn_table)

    console.print(f"\n[dim]Artifacts saved to:[/dim] [cyan]{result.output_dir}[/cyan]")
    for name, path in result.artifacts.items():
        console.print(f"[dim]- {name}:[/dim] [cyan]{path}[/cyan]")
    if not no_report:
        try:
            report_path = generate_risk_report(result)
            console.print(f"[dim]- report:[/dim] [cyan]{report_path}[/cyan]")
            console.print(f"\n[dim]Open with:[/dim]  open {report_path}")
        except Exception as exc:
            console.print(f"[yellow]Risk report generation failed:[/yellow] {exc}")


@app.command("montecarlo")
def montecarlo_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved portfolio run"),
    method: str = typer.Option(
        "permutation",
        "--method",
        "-m",
        help="Simulation method: permutation | bootstrap | block_bootstrap | normal | t | copula",
    ),
    sims: int = typer.Option(1000, "--sims", "-n", help="Number of Monte Carlo simulations"),
) -> None:
    """
    Run Monte Carlo simulations on a saved portfolio backtest.
    """
    try:
        run_path = resolve_run_path(run_id)
    except FileNotFoundError:
        console.print(f"[red]Portfolio run not found:[/red] {run_id}")
        raise typer.Exit(1)

    # Load historical portfolio returns
    ret_path = run_path / "returns.parquet"
    if not ret_path.exists():
        console.print(f"[red]Returns data missing in run:[/red] {run_path}")
        raise typer.Exit(1)

    returns_df = pl.read_parquet(ret_path)
    hist_returns = returns_df["daily_return"].drop_nulls().to_numpy()

    console.print(
        f"[dim]Loaded {len(hist_returns)} days of historical returns for run '{run_id}'.[/dim]"
    )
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
        console.print(
            "[dim]Copula requires multivariate data. Loading symbols from weights...[/dim]"
        )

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

    console.print(
        Panel(
            f"[bold cyan]Monte Carlo Results ({method})[/bold cyan]\n"
            f"Simulations: {sims:,}  |  Duration: {len(hist_returns)} days",
            border_style="cyan",
        )
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row("Median Terminal Wealth", f"${res['median_terminal_wealth']:,.2f}")
    table.add_row("Mean Terminal Wealth", f"${res['mean_terminal_wealth']:,.2f}")
    table.add_row(
        "5th Percentile Wealth", f"[red]${res['percentile_5_terminal_wealth']:,.2f}[/red]"
    )
    table.add_row(
        "95th Percentile Wealth", f"[green]${res['percentile_95_terminal_wealth']:,.2f}[/green]"
    )
    table.add_row("Probability of Loss", f"{res['prob_loss'] * 100:.1f}%")
    table.add_row("Median Max Drawdown", f"{res['median_max_drawdown'] * 100:.1f}%")
    table.add_row(
        "5th Percentile Max Drawdown", f"[red]{res['percentile_5_max_drawdown'] * 100:.1f}%[/red]"
    )

    console.print(table)

    # Save results to the run folder
    np.save(run_path / f"mc_{method}_paths.npy", res["equity_paths"])
    console.print(f"\n[dim]Saved simulated equity paths to {run_path}/mc_{method}_paths.npy[/dim]")


@app.command("stress")
def stress_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved portfolio run"),
    scenario: str = typer.Option(
        "gfc",
        "--scenario",
        "-s",
        help="Scenario: gfc | covid | dot_com | black_monday | euro_debt | rate_shock | synthetic",
    ),
    shock_pct: float = typer.Option(-0.20, "--shock", help="Synthetic shock size (e.g. -0.20)"),
) -> None:
    """Run a stress test scenario on the historical portfolio equity curve."""
    try:
        run_path = resolve_run_path(run_id)
    except FileNotFoundError:
        console.print(f"[red]Portfolio run not found:[/red] {run_id}")
        raise typer.Exit(1)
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

        console.print(
            f"[cyan]Applying Synthetic Shock ({shock_pct * 100:.1f}%) "
            "with 60-day recovery...[/cyan]"
        )
        shocked_ret = generate_synthetic_shock(hist_returns, shock_pct=shock_pct)
        # Convert to equity
        shock_eq = 100_000 * np.cumprod(1 + shocked_ret.to_numpy())
        max_dd = float(
            np.min((shock_eq - np.maximum.accumulate(shock_eq)) / np.maximum.accumulate(shock_eq))
        )

        console.print(f"Max Drawdown during Synthetic Shock: [red]{max_dd * 100:.1f}%[/red]")
        return

    from quantlab.risk_lab.scenarios import HISTORICAL_SCENARIOS, apply_historical_scenario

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
    bench_dd = np.min(
        (bench_vals - np.maximum.accumulate(bench_vals)) / np.maximum.accumulate(bench_vals)
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Strategy", justify="right")
    table.add_column("Benchmark", justify="right")

    table.add_row(
        "Total Return",
        f"[{'green' if port_ret > 0 else 'red'}]{port_ret * 100:+.1f}%[/]",
        f"[{'green' if bench_ret > 0 else 'red'}]{bench_ret * 100:+.1f}%[/]",
    )
    table.add_row(
        "Max Drawdown", f"[red]{port_dd * 100:.1f}%[/red]", f"[red]{bench_dd * 100:.1f}%[/red]"
    )
    console.print(table)


@app.command("regime")
def regime_cmd(
    run_id: str = typer.Option(..., "--run", "-r", help="ID/Path of a saved portfolio run"),
    sims: int = typer.Option(1000, "--sims", "-n", help="Number of Monte Carlo simulations"),
    duration: int = typer.Option(252, "--duration", "-d", help="Simulation duration in days"),
) -> None:
    """Run a Markov Regime-Switching Monte Carlo simulation."""
    try:
        run_path = resolve_run_path(run_id)
    except FileNotFoundError:
        console.print(f"[red]Portfolio run not found:[/red] {run_id}")
        raise typer.Exit(1)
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
        console.print(
            "[yellow]Not enough bear market history. Cannot simulate regime switching.[/yellow]"
        )
        raise typer.Exit(1)

    from quantlab.risk_lab.regime_sim import simulate_regime_switching

    console.print(
        f"[cyan]Running {sims:,} Regime-Switching Monte Carlo simulations "
        f"({duration} days)...[/cyan]"
    )

    simulated_returns = simulate_regime_switching(
        returns_bull,
        returns_bear,
        n_sims=sims,
        T=duration,
        p_bull_bull=0.98,  # stays in bull 98% of days
        p_bear_bear=0.95,  # stays in bear 95% of days
    )

    from quantlab.risk_lab.monte_carlo import evaluate_paths

    res = evaluate_paths(simulated_returns, initial_capital=100_000)

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Median Terminal Wealth", f"${res['median_terminal_wealth']:,.2f}")
    table.add_row(
        "5th Percentile Wealth", f"[red]${res['percentile_5_terminal_wealth']:,.2f}[/red]"
    )
    table.add_row("Median Max Drawdown", f"{res['median_max_drawdown'] * 100:.1f}%")
    table.add_row(
        "5th Percentile Max Drawdown", f"[red]{res['percentile_5_max_drawdown'] * 100:.1f}%[/red]"
    )

    console.print(table)
