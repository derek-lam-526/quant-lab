"""CLI commands for active trading lab."""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantlab.qdata.storage import DataStore
from quantlab.qdata.transforms import build_price_matrix
from quantlab.qdata.universe import load_universe
from quantlab.trading_lab.backtest import run_active_backtest

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()
KNOWN_STRATEGIES = {"macd_rsi", "stat_arb", "bollinger"}


def _parse_symbols(symbols: str | None) -> list[str]:
    return [s.strip().upper() for s in (symbols or "").split(",") if s.strip()]


def _warn_missing_data(symbols: list[str], df: pl.DataFrame, layer: str) -> list[str]:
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
    return missing


def _filter_sort_runs(
    runs: list[dict],
    query: str | None,
    sort_by: str,
    descending: bool,
    limit: int,
) -> list[dict]:
    if query:
        terms = [term.strip().lower() for term in query.split(",") if term.strip()]
        search_keys = ("run_id", "strategy", "symbols")
        runs = [
            run
            for run in runs
            if all(
                term in " ".join(str(run.get(key, "")).lower() for key in search_keys)
                for term in terms
            )
        ]
    sort_key = {
        "date": "run_id",
        "cagr": "cagr_pct",
        "sharpe": "sharpe",
        "drawdown": "max_drawdown_pct",
        "return": "total_return_pct",
        "strategy": "strategy",
    }.get(sort_by, "run_id")

    def key(run: dict) -> str | float:
        value = run.get(sort_key)
        if value is None:
            return -float("inf") if descending else float("inf")
        if isinstance(value, (int, float, str)):
            return value
        return str(value)

    return sorted(runs, key=key, reverse=descending)[:limit]


def _print_trading_summary(result) -> None:
    m = result.metrics
    bm = m.get("benchmark", {})
    cfg = result.config

    console.print()
    console.print(Panel(
        f"[bold cyan]{cfg.name}[/bold cyan]  [dim]({cfg.strategy})[/dim]\n"
        f"Period: {cfg.start} -> {cfg.end}  |  "
        f"Capital: ${cfg.initial_capital:,.0f}  |  "
        f"{m.get('trade_count', 0)} trades  |  {m.get('fill_count', 0)} fills",
        border_style="cyan",
    ))

    table = Table(show_header=True, header_style="bold cyan", show_lines=False)
    table.add_column("Metric")
    table.add_column("Strategy", justify="right")
    table.add_column(f"Benchmark ({cfg.benchmark})", justify="right")

    rows = [
        ("Total Return", f"{m.get('total_return_pct', 0):+.1f}%", f"{bm.get('total_return_pct', 0):+.1f}%"),
        ("Ann. Return (CAGR)", f"{m.get('cagr_pct', 0):+.2f}%", f"{bm.get('cagr_pct', 0):+.2f}%"),
        ("Ann. Volatility", f"{m.get('annualised_vol_pct', 0):.2f}%", f"{bm.get('annualised_vol_pct', 0):.2f}%"),
        ("Sharpe Ratio", f"{m.get('sharpe', 0):.3f}", f"{bm.get('sharpe', 0):.3f}"),
        ("Sortino Ratio", f"{m.get('sortino', 0):.3f}", f"{bm.get('sortino', 0):.3f}"),
        ("Max Drawdown", f"{m.get('max_drawdown_pct', 0):.1f}%", f"{bm.get('max_drawdown_pct', 0):.1f}%"),
        ("Calmar Ratio", f"{m.get('calmar', 0):.3f}", f"{bm.get('calmar', 0):.3f}"),
        ("Trade Win Rate", f"{m.get('trade_win_rate_pct', 0):.1f}%", ""),
        ("Trade Profit Factor", f"{m.get('trade_profit_factor', 0):.2f}", ""),
        ("Payoff Ratio", f"{m.get('payoff_ratio', 0):.2f}", ""),
        ("Total Turnover", f"{m.get('total_turnover', 0):.2f}x", ""),
        ("Cost Drag", f"{m.get('total_cost_drag_pct', 0):.2f}%", ""),
        ("Best Day", f"{m.get('best_day_pct', 0):.2f}%", f"{bm.get('best_day_pct', 0):.2f}%"),
        ("Worst Day", f"{m.get('worst_day_pct', 0):.2f}%", f"{bm.get('worst_day_pct', 0):.2f}%"),
        ("Beta", f"{m.get('beta', 0):.2f}", "1.00"),
        ("Jensen's Alpha", f"{m.get('alpha_pct', 0):+.2f}%", "0.00%"),
        ("VaR 95%", f"{m.get('var_95_pct', 0):.2f}%", f"{bm.get('var_95_pct', 0):.2f}%"),
    ]
    for metric, strat_val, bench_val in rows:
        table.add_row(metric, strat_val, bench_val)
    console.print(table)


@app.command("run")
def run_cmd(
    strategy: str = typer.Option(
        "macd_rsi",
        "--strategy",
        "-m",
        help="Strategy: macd_rsi | stat_arb | bollinger",
    ),
    universe: str | None = typer.Option(None, "--universe", "-u", help="Universe name"),
    symbols: str | None = typer.Option(
        None,
        "--symbols",
        "-s",
        help="Comma-separated tickers, e.g. SPY,QQQ",
    ),
    shorts: bool = typer.Option(False, "--shorts", help="Allow short selling"),
    name: str = typer.Option("Active Trading Run", "--name", "-n", help="Run name"),
    start: str = typer.Option("2010-01-01", "--start", help="Start date"),
    layer: str = typer.Option("bronze", "--layer", help="Data layer"),
    price_col: str = typer.Option("adjusted_close", "--price-col", help="Price column to use"),
    benchmark: str = typer.Option("SPY", "--benchmark", help="Benchmark symbol"),
    fee_bps: float = typer.Option(
        5.0,
        "--fee-bps",
        help="Execution cost in basis points per turnover",
    ),
    execution_lag: int = typer.Option(1, "--execution-lag", help="Bars between signal and fill"),
) -> None:
    """Run an active trading strategy on a universe or custom ticker list."""
    
    from quantlab.trading_lab.strategies import (
        BollingerReversionStrategy,
        MacdRsiStrategy,
        StatArbStrategy,
    )

    strategy = strategy.lower()
    if strategy == "macd_rsi":
        strat = MacdRsiStrategy(allow_shorts=shorts)
    elif strategy == "stat_arb":
        strat = StatArbStrategy()
    elif strategy == "bollinger":
        strat = BollingerReversionStrategy(allow_shorts=shorts)
    else:
        logger.error(f"Unknown strategy: {strategy}")
        raise typer.Exit(1)
        
    if universe:
        u = load_universe(universe)
        sym_list = u.symbols
        run_universe = universe
    elif symbols:
        if symbols.strip().lower() in KNOWN_STRATEGIES:
            console.print(
                "[red]-s/--symbols is for tickers now.[/red] "
                f"Use [bold]--strategy {symbols.strip().lower()}[/bold] "
                f"or [bold]-m {symbols.strip().lower()}[/bold]."
            )
            raise typer.Exit(1)
        sym_list = _parse_symbols(symbols)
        run_universe = None
    else:
        console.print("[red]Provide --universe or --symbols.[/red]")
        raise typer.Exit(1)
    if not sym_list:
        console.print("[red]No symbols provided.[/red]")
        raise typer.Exit(1)
    benchmark_sym = benchmark.upper()

    store = DataStore()
    
    # Load prices
    requested = list(dict.fromkeys(sym_list + [benchmark_sym]))
    df = store.read_bars(layer=layer, dataset="bars", symbols=requested)
    if df.is_empty():
        console.print(
            f"[red]No data found in {layer}/bars for {', '.join(requested)}.[/red]\n"
            f"[dim]Run: quantlab data ingest --symbols {','.join(requested)} "
            f"--source yahoo --layer {layer}[/dim]"
        )
        raise typer.Exit(1)
    missing = _warn_missing_data(requested, df, layer)
    tradable_missing = [s for s in sym_list if s in missing]
    if tradable_missing:
        console.print("[yellow]Continuing with available tickers only.[/yellow]")

    # Filter by start date
    df = df.filter(pl.col("timestamp") >= pl.lit(start).str.to_datetime())
    if df.is_empty():
        console.print(f"[red]No data after start date {start}. Try an earlier --start.[/red]")
        raise typer.Exit(1)
    
    selected_price_col = price_col if price_col in df.columns else "close"
    prices = build_price_matrix(df, price_col=selected_price_col)
    cols = [c for c in sym_list if c in prices.columns]
    if not cols:
        console.print("[red]None of the requested trading symbols are available after filtering.[/red]")
        raise typer.Exit(1)
    prices = prices.select(["timestamp"] + cols).with_columns([
        pl.col(c).forward_fill() for c in cols
    ]).drop_nulls()
    if len(prices) < 30:
        console.print(
            f"[yellow]Only {len(prices)} aligned price bars available. "
            "Results may be unstable; ingest more history if possible.[/yellow]"
        )
    
    bench_df = df.filter(pl.col("symbol") == benchmark_sym)
    if not bench_df.is_empty():
        bench_df = bench_df.filter(pl.col("timestamp") >= pl.lit(start).str.to_datetime())
        bench_price_col = selected_price_col if selected_price_col in bench_df.columns else "close"
        bench_prices = build_price_matrix(bench_df, price_col=bench_price_col)
        bench_prices = bench_prices.select(
            ["timestamp", pl.col(benchmark_sym).forward_fill().alias("benchmark_value")]
        ).drop_nulls()
    else:
        # Fallback to zeros if no SPY
        bench_prices = pl.DataFrame({
            "timestamp": prices["timestamp"],
            "benchmark_value": np.ones(len(prices))
        })
        
    # Align dates
    prices = prices.join(bench_prices, on="timestamp", how="inner")
    bench_prices = prices.select(["timestamp", "benchmark_value"])
    prices = prices.drop("benchmark_value")
    
    result = run_active_backtest(
        strategy=strat,
        prices=prices,
        benchmark_prices=bench_prices,
        run_name=name,
        benchmark=benchmark_sym,
        fee_bps=fee_bps,
        execution_lag=execution_lag,
        layer=layer,
        price_col=selected_price_col,
        universe=run_universe,
    )
    _print_trading_summary(result)
    if result.run_dir is not None:
        console.print(f"\n[dim]Run saved to:[/dim] [cyan]{result.run_dir}[/cyan]")
        report_path = result.run_dir / "report.html"
        if report_path.exists():
            console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
            console.print(f"[dim]Open with:[/dim]  open {report_path}")


@app.command("runs")
def runs_cmd(
    limit: int = typer.Option(50, "--limit", "-n", help="Maximum runs to show"),
    query: str | None = typer.Option(
        None,
        "--filter",
        "-f",
        help="Comma-separated filters across run id, symbols, strategy",
    ),
    sort_by: str = typer.Option(
        "date",
        "--sort",
        help="date | cagr | sharpe | drawdown | return | strategy",
    ),
    ascending: bool = typer.Option(False, "--asc", help="Sort ascending"),
) -> None:
    """List saved active trading runs."""
    from quantlab.trading_lab.run_manager import list_trading_runs

    runs = _filter_sort_runs(list_trading_runs(), query, sort_by, not ascending, limit)
    if not runs:
        console.print("[yellow]No trading runs found.[/yellow]")
        return

    table = Table(title="Saved Trading Runs", header_style="bold cyan")
    table.add_column("Short ID", style="cyan", no_wrap=True)
    table.add_column("Run ID", style="cyan", max_width=50)
    table.add_column("Strategy")
    table.add_column("Symbols", max_width=28)
    table.add_column("CAGR", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Report", justify="center")
    for run in runs:
        table.add_row(
            str(run.get("short_id", "")),
            run["run_id"],
            str(run.get("strategy", "")),
            str(run.get("symbols", "")),
            f"{run.get('cagr_pct') or 0:+.1f}%",
            f"{run.get('sharpe') or 0:.3f}",
            f"{run.get('max_drawdown_pct') or 0:.1f}%",
            "yes" if run.get("has_report") else "no",
        )
    console.print(table)


@app.command("report")
def report_cmd(
    run: str = typer.Option(..., "--run", help="Trading run id, partial id, or run directory"),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report in a browser"),
) -> None:
    """Show the report path for a saved trading run."""
    import webbrowser

    from quantlab.trading_lab.run_manager import resolve_trading_run

    run_path = resolve_trading_run(run)
    report_path = run_path / "report.html"
    if not report_path.exists():
        console.print(f"[red]Report missing for trading run:[/red] {run_path}")
        raise typer.Exit(1)
    console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
    console.print(f"[dim]Open with:[/dim]  open {report_path}")
    if open_report:
        webbrowser.open(report_path.resolve().as_uri())
