"""CLI commands for active trading lab."""

from __future__ import annotations

import logging
import typer
import polars as pl
import numpy as np
from typing import Optional

from quantlab.qdata.storage import DataStore
from quantlab.qdata.universe import load_universe
from quantlab.qdata.transforms import build_price_matrix

from quantlab.trading_lab.strategies.macd_rsi import MacdRsiStrategy
from quantlab.trading_lab.backtest import run_active_backtest

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)


@app.command("run")
def run_cmd(
    strategy: str = typer.Option("macd_rsi", "--strategy", "-s", help="Strategy: macd_rsi | stat_arb | bollinger"),
    universe: str = typer.Option(..., "--universe", "-u", help="Universe name"),
    shorts: bool = typer.Option(False, "--shorts", help="Allow short selling"),
    name: str = typer.Option("Active Trading Run", "--name", "-n", help="Run name"),
    start: str = typer.Option("2010-01-01", "--start", help="Start date"),
    layer: str = typer.Option("bronze", "--layer", help="Data layer"),
    price_col: str = typer.Option("adjusted_close", "--price-col", help="Price column to use"),
    benchmark: str = typer.Option("SPY", "--benchmark", help="Benchmark symbol"),
    fee_bps: float = typer.Option(5.0, "--fee-bps", help="Execution cost in basis points per turnover"),
    execution_lag: int = typer.Option(1, "--execution-lag", help="Bars between signal and fill"),
) -> None:
    """Run an active trading strategy on a universe."""
    
    from quantlab.trading_lab.strategies import MacdRsiStrategy, StatArbStrategy, BollingerReversionStrategy
    
    if strategy == "macd_rsi":
        strat = MacdRsiStrategy(allow_shorts=shorts)
    elif strategy == "stat_arb":
        strat = StatArbStrategy()
    elif strategy == "bollinger":
        strat = BollingerReversionStrategy(allow_shorts=shorts)
    else:
        logger.error(f"Unknown strategy: {strategy}")
        raise typer.Exit(1)
        
    u = load_universe(universe)
    store = DataStore()
    
    # Load prices
    df = store.read_bars(layer=layer, dataset="bars", symbols=u.symbols)
    if df.is_empty():
        logger.error("No data found.")
        raise typer.Exit(1)
        
    # Filter by start date
    df = df.filter(pl.col("timestamp") >= pl.lit(start).str.to_datetime())
    
    selected_price_col = price_col if price_col in df.columns else "close"
    prices = build_price_matrix(df, price_col=selected_price_col)
    cols = [c for c in u.symbols if c in prices.columns]
    prices = prices.select(["timestamp"] + cols).with_columns([
        pl.col(c).forward_fill() for c in cols
    ]).drop_nulls()
    
    bench_df = store.read_bars(layer=layer, dataset="bars", symbols=[benchmark])
    if not bench_df.is_empty():
        bench_df = bench_df.filter(pl.col("timestamp") >= pl.lit(start).str.to_datetime())
        bench_price_col = selected_price_col if selected_price_col in bench_df.columns else "close"
        bench_prices = build_price_matrix(bench_df, price_col=bench_price_col)
        bench_prices = bench_prices.select(
            ["timestamp", pl.col(benchmark).forward_fill().alias("benchmark_value")]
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
    
    run_active_backtest(
        strategy=strat,
        prices=prices,
        benchmark_prices=bench_prices,
        run_name=name,
        benchmark=benchmark,
        fee_bps=fee_bps,
        execution_lag=execution_lag,
        layer=layer,
        price_col=selected_price_col,
        universe=universe,
    )
