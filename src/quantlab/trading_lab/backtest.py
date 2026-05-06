"""Vectorized active trading backtester with explicit run artifacts."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from quantlab.portfolio_lab.metrics import compute_summary
from quantlab.settings import settings
from quantlab.trading_lab.strategies.base import TradingStrategy

logger = logging.getLogger(__name__)


@dataclass
class TradingBacktestConfig:
    """All parameters needed to reproduce an active trading backtest."""

    name: str
    strategy: str
    symbols: list[str]
    start: str
    end: str
    initial_capital: float = 100_000.0
    fee_bps: float = 5.0
    execution_lag: int = 1
    benchmark: str = "SPY"
    risk_free_rate: float = 0.04
    layer: str = "bronze"
    price_col: str = "adjusted_close"
    universe: str | None = None
    lab_type: str = "trading"


@dataclass
class TradingBacktestResult:
    """Full output of an active trading run."""

    config: TradingBacktestConfig
    model_name: str
    price_history: pl.DataFrame
    equity_curve: pl.DataFrame
    returns: pl.DataFrame
    signals: pl.DataFrame
    positions: pl.DataFrame
    orders: pl.DataFrame
    fills: pl.DataFrame
    trades: pl.DataFrame
    exposures: pl.DataFrame
    costs: pl.DataFrame
    symbol_pnl: pl.DataFrame
    indicators: dict[str, pl.DataFrame]
    metrics: dict[str, Any]
    run_dir: Path | None = None


def _wide_to_long(df: pl.DataFrame, value_name: str) -> pl.DataFrame:
    symbols = [c for c in df.columns if c != "timestamp"]
    if not symbols:
        return pl.DataFrame(schema={"timestamp": df.schema.get("timestamp", pl.Datetime), "symbol": pl.Utf8, value_name: pl.Float64})
    return df.unpivot(index="timestamp", on=symbols, variable_name="symbol", value_name=value_name)


def _safe_returns(price_arr: np.ndarray) -> np.ndarray:
    returns = np.zeros_like(price_arr, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        returns[1:] = (price_arr[1:] - price_arr[:-1]) / price_arr[:-1]
    return np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)


def _build_order_fill_ledgers(
    timestamps: list[Any],
    symbols: list[str],
    prices: np.ndarray,
    holdings: np.ndarray,
    equity: np.ndarray,
    fee_bps: float,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    order_rows: list[dict[str, Any]] = []
    fill_rows: list[dict[str, Any]] = []

    previous = np.zeros(len(symbols))
    for t_idx, ts in enumerate(timestamps):
        delta = holdings[t_idx] - previous
        previous_equity = float(equity[t_idx - 1]) if t_idx > 0 else float(equity[0])
        for s_idx, sym in enumerate(symbols):
            dw = float(delta[s_idx])
            if abs(dw) < 1e-8:
                continue
            side = "buy" if dw > 0 else "sell"
            price = float(prices[t_idx, s_idx])
            notional = abs(dw) * previous_equity
            cost = notional * fee_bps / 10_000.0
            signed_notional = dw * previous_equity
            order_id = f"{t_idx:06d}-{sym}"
            row = {
                "order_id": order_id,
                "timestamp": ts,
                "symbol": sym,
                "side": side,
                "target_weight": float(holdings[t_idx, s_idx]),
                "previous_weight": float(previous[s_idx]),
                "delta_weight": dw,
                "requested_notional": signed_notional,
                "status": "filled",
            }
            order_rows.append(row)
            fill_rows.append({
                "order_id": order_id,
                "timestamp": ts,
                "symbol": sym,
                "side": side,
                "fill_price": price,
                "fill_weight": dw,
                "fill_notional": signed_notional,
                "abs_notional": notional,
                "cost": cost,
                "slippage_bps": fee_bps,
            })
        previous = holdings[t_idx].copy()

    order_schema = {
        "order_id": pl.Utf8,
        "timestamp": pl.Datetime,
        "symbol": pl.Utf8,
        "side": pl.Utf8,
        "target_weight": pl.Float64,
        "previous_weight": pl.Float64,
        "delta_weight": pl.Float64,
        "requested_notional": pl.Float64,
        "status": pl.Utf8,
    }
    fill_schema = {
        "order_id": pl.Utf8,
        "timestamp": pl.Datetime,
        "symbol": pl.Utf8,
        "side": pl.Utf8,
        "fill_price": pl.Float64,
        "fill_weight": pl.Float64,
        "fill_notional": pl.Float64,
        "abs_notional": pl.Float64,
        "cost": pl.Float64,
        "slippage_bps": pl.Float64,
    }
    return (
        pl.DataFrame(order_rows) if order_rows else pl.DataFrame(schema=order_schema),
        pl.DataFrame(fill_rows) if fill_rows else pl.DataFrame(schema=fill_schema),
    )


def _build_round_trips(
    timestamps: list[Any],
    symbols: list[str],
    prices: np.ndarray,
    holdings: np.ndarray,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for s_idx, sym in enumerate(symbols):
        open_trade: dict[str, Any] | None = None
        prev_sign = 0
        for t_idx, ts in enumerate(timestamps):
            weight = float(holdings[t_idx, s_idx])
            sign = 1 if weight > 1e-8 else -1 if weight < -1e-8 else 0
            price = float(prices[t_idx, s_idx])

            if prev_sign == 0 and sign != 0:
                open_trade = {
                    "symbol": sym,
                    "side": "long" if sign > 0 else "short",
                    "entry_timestamp": ts,
                    "entry_price": price,
                    "entry_weight": abs(weight),
                    "entry_index": t_idx,
                }
            elif prev_sign != 0 and sign != prev_sign and open_trade is not None:
                direction = 1 if open_trade["side"] == "long" else -1
                gross_return = direction * (price / open_trade["entry_price"] - 1.0)
                rows.append({
                    "symbol": sym,
                    "side": open_trade["side"],
                    "entry_timestamp": open_trade["entry_timestamp"],
                    "exit_timestamp": ts,
                    "entry_price": float(open_trade["entry_price"]),
                    "exit_price": price,
                    "entry_weight": float(open_trade["entry_weight"]),
                    "holding_period_bars": int(t_idx - open_trade["entry_index"]),
                    "gross_return": float(gross_return),
                    "realized_pnl_weighted": float(gross_return * open_trade["entry_weight"]),
                    "exit_reason": "reversal" if sign != 0 else "flat",
                })
                open_trade = None
                if sign != 0:
                    open_trade = {
                        "symbol": sym,
                        "side": "long" if sign > 0 else "short",
                        "entry_timestamp": ts,
                        "entry_price": price,
                        "entry_weight": abs(weight),
                        "entry_index": t_idx,
                    }
            prev_sign = sign

        if open_trade is not None:
            final_price = float(prices[-1, s_idx])
            direction = 1 if open_trade["side"] == "long" else -1
            gross_return = direction * (final_price / open_trade["entry_price"] - 1.0)
            rows.append({
                "symbol": sym,
                "side": open_trade["side"],
                "entry_timestamp": open_trade["entry_timestamp"],
                "exit_timestamp": timestamps[-1],
                "entry_price": float(open_trade["entry_price"]),
                "exit_price": final_price,
                "entry_weight": float(open_trade["entry_weight"]),
                "holding_period_bars": int(len(timestamps) - 1 - open_trade["entry_index"]),
                "gross_return": float(gross_return),
                "realized_pnl_weighted": float(gross_return * open_trade["entry_weight"]),
                "exit_reason": "open_at_end",
            })

    schema = {
        "symbol": pl.Utf8,
        "side": pl.Utf8,
        "entry_timestamp": pl.Datetime,
        "exit_timestamp": pl.Datetime,
        "entry_price": pl.Float64,
        "exit_price": pl.Float64,
        "entry_weight": pl.Float64,
        "holding_period_bars": pl.Int64,
        "gross_return": pl.Float64,
        "realized_pnl_weighted": pl.Float64,
        "exit_reason": pl.Utf8,
    }
    return pl.DataFrame(rows) if rows else pl.DataFrame(schema=schema)


def _symbol_pnl(
    symbols: list[str],
    holdings: np.ndarray,
    asset_returns: np.ndarray,
    fills: pl.DataFrame,
    trades: pl.DataFrame,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    pnl_by_symbol = np.sum(holdings * asset_returns, axis=0)
    for idx, sym in enumerate(symbols):
        sym_trades = trades.filter(pl.col("symbol") == sym) if not trades.is_empty() else trades
        sym_fills = fills.filter(pl.col("symbol") == sym) if not fills.is_empty() else fills
        trade_count = len(sym_trades)
        wins = sym_trades.filter(pl.col("gross_return") > 0) if trade_count else sym_trades
        avg_win = wins["gross_return"].mean() if trade_count and len(wins) else 0.0
        losses = sym_trades.filter(pl.col("gross_return") < 0) if trade_count else sym_trades
        avg_loss = losses["gross_return"].mean() if trade_count and len(losses) else 0.0
        rows.append({
            "symbol": sym,
            "pnl_contribution": float(pnl_by_symbol[idx]),
            "trade_count": trade_count,
            "fill_count": len(sym_fills),
            "hit_rate": float(len(wins) / trade_count) if trade_count else 0.0,
            "average_win": float(avg_win or 0.0),
            "average_loss": float(avg_loss or 0.0),
            "average_abs_weight": float(np.mean(np.abs(holdings[:, idx]))),
        })
    return pl.DataFrame(rows)


def _save_result(result: TradingBacktestResult, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    result.run_dir = run_dir

    (run_dir / "config.json").write_text(
        json.dumps({**asdict(result.config), "generated_at": datetime.now().isoformat()}, indent=2, default=str),
        encoding="utf-8",
    )
    metrics_clean = {k: v for k, v in result.metrics.items() if k != "benchmark"}
    metrics_clean["benchmark_metrics"] = result.metrics.get("benchmark", {})
    (run_dir / "metrics.json").write_text(json.dumps(metrics_clean, indent=2, default=str), encoding="utf-8")

    artifacts = {
        "price_history.parquet": result.price_history,
        "equity_curve.parquet": result.equity_curve,
        "returns.parquet": result.returns,
        "signals.parquet": result.signals,
        "positions.parquet": result.positions,
        "orders.parquet": result.orders,
        "fills.parquet": result.fills,
        "trades.parquet": result.trades,
        "exposures.parquet": result.exposures,
        "costs.parquet": result.costs,
        "symbol_pnl.parquet": result.symbol_pnl,
    }
    for filename, df in artifacts.items():
        df.write_parquet(run_dir / filename)

    ind_dir = run_dir / "indicators"
    ind_dir.mkdir(exist_ok=True)
    for sym, ind_df in result.indicators.items():
        ind_df.write_parquet(ind_dir / f"{sym}.parquet")

    return run_dir


def run_active_backtest(
    strategy: TradingStrategy,
    prices: pl.DataFrame,
    benchmark_prices: pl.DataFrame,
    initial_capital: float = 100_000.0,
    fee_bps: float = 5.0,
    execution_lag: int = 1,
    run_name: str = "Active Trading",
    benchmark: str = "SPY",
    risk_free_rate: float = 0.04,
    layer: str = "bronze",
    price_col: str = "adjusted_close",
    universe: str | None = None,
    output_dir: Path | None = None,
    generate_report: bool = True,
) -> TradingBacktestResult:
    """
    Run a vectorized active trading backtest.

    A signal generated at bar T becomes a target holding at T + execution_lag.
    Reports and saved artifacts are generated from this result object only.
    """
    logger.info("Generating signals using %s...", strategy.name)

    prices = prices.sort("timestamp")
    signals_wide, indicators = strategy.generate_signals(prices)
    signals_wide = signals_wide.sort("timestamp")

    symbols = [c for c in prices.columns if c != "timestamp"]
    price_arr = prices.select(symbols).to_numpy().astype(float)
    signal_arr = signals_wide.select(symbols).to_numpy().astype(float)
    signal_arr = np.nan_to_num(signal_arr, nan=0.0, posinf=0.0, neginf=0.0)

    holdings = np.zeros_like(signal_arr)
    if execution_lag > 0:
        holdings[execution_lag:] = signal_arr[:-execution_lag]
    else:
        holdings = signal_arr.copy()

    abs_sum = np.sum(np.abs(holdings), axis=1, keepdims=True)
    holdings = holdings / np.where(abs_sum > 1.0, abs_sum, 1.0)

    asset_returns = _safe_returns(price_arr)
    gross_returns = np.sum(holdings * asset_returns, axis=1)

    trade_size = np.zeros_like(holdings)
    trade_size[0] = np.abs(holdings[0])
    trade_size[1:] = np.abs(holdings[1:] - holdings[:-1])
    turnover = np.sum(trade_size, axis=1)
    fee_returns = turnover * (fee_bps / 10_000.0)
    net_returns = gross_returns - fee_returns
    equity = initial_capital * np.cumprod(1 + net_returns)

    benchmark_prices = benchmark_prices.sort("timestamp")
    bench_arr = benchmark_prices["benchmark_value"].to_numpy().astype(float)
    bench_returns = _safe_returns(bench_arr.reshape(-1, 1)).reshape(-1)
    bench_equity = initial_capital * np.cumprod(1 + bench_returns)

    timestamps = prices["timestamp"].to_list()
    equity_df = pl.DataFrame({
        "timestamp": prices["timestamp"],
        "portfolio_value": equity,
        "benchmark_value": bench_equity,
    })
    returns_df = pl.DataFrame({
        "timestamp": prices["timestamp"],
        "daily_return": net_returns,
        "gross_return": gross_returns,
        "fee_return": fee_returns,
        "benchmark_return": bench_returns,
    })
    signals_long = _wide_to_long(signals_wide, "signal")

    position_rows: list[dict[str, Any]] = []
    for t_idx, ts in enumerate(timestamps):
        for s_idx, sym in enumerate(symbols):
            weight = float(holdings[t_idx, s_idx])
            position_rows.append({
                "timestamp": ts,
                "symbol": sym,
                "weight": weight,
                "price": float(price_arr[t_idx, s_idx]),
                "position_value": weight * float(equity[t_idx]),
            })
    positions_df = pl.DataFrame(position_rows)

    exposures_df = pl.DataFrame({
        "timestamp": prices["timestamp"],
        "gross_exposure": np.sum(np.abs(holdings), axis=1),
        "net_exposure": np.sum(holdings, axis=1),
        "long_exposure": np.sum(np.clip(holdings, 0, None), axis=1),
        "short_exposure": np.sum(np.clip(holdings, None, 0), axis=1),
        "turnover": turnover,
        "fee_drag": fee_returns,
    })
    costs_df = pl.DataFrame({
        "timestamp": prices["timestamp"],
        "turnover": turnover,
        "fee_bps": [fee_bps] * len(timestamps),
        "cost_return": fee_returns,
        "cost_amount": fee_returns * np.maximum(equity, initial_capital),
    })

    orders_df, fills_df = _build_order_fill_ledgers(timestamps, symbols, price_arr, holdings, equity, fee_bps)
    trades_df = _build_round_trips(timestamps, symbols, price_arr, holdings)
    symbol_pnl_df = _symbol_pnl(symbols, holdings, asset_returns, fills_df, trades_df)

    metrics = compute_summary(
        equity=pl.Series(equity),
        returns=pl.Series(net_returns),
        risk_free_rate=risk_free_rate,
        label=run_name,
        benchmark_returns=pl.Series(bench_returns),
    )
    bench_metrics = compute_summary(
        equity=pl.Series(bench_equity),
        returns=pl.Series(bench_returns),
        risk_free_rate=risk_free_rate,
        label=f"{benchmark} (benchmark)",
        benchmark_returns=pl.Series(bench_returns),
    )
    metrics["benchmark"] = bench_metrics
    metrics["trade_count"] = len(trades_df)
    metrics["fill_count"] = len(fills_df)
    metrics["total_turnover"] = float(np.sum(turnover))
    metrics["total_cost_pct"] = float(np.sum(fee_returns) * 100)

    cfg = TradingBacktestConfig(
        name=run_name,
        strategy=strategy.name,
        symbols=symbols,
        start=str(timestamps[0])[:10],
        end=str(timestamps[-1])[:10],
        initial_capital=initial_capital,
        fee_bps=fee_bps,
        execution_lag=execution_lag,
        benchmark=benchmark,
        risk_free_rate=risk_free_rate,
        layer=layer,
        price_col=price_col,
        universe=universe,
    )
    result = TradingBacktestResult(
        config=cfg,
        model_name=strategy.name,
        price_history=prices,
        equity_curve=equity_df,
        returns=returns_df,
        signals=signals_long,
        positions=positions_df,
        orders=orders_df,
        fills=fills_df,
        trades=trades_df,
        exposures=exposures_df,
        costs=costs_df,
        symbol_pnl=symbol_pnl_df,
        indicators=indicators,
        metrics=metrics,
    )

    ts = datetime.now().strftime("%Y-%m-%dT%H-%M")
    slug = run_name.lower().replace(" ", "_").replace("/", "-")[:48]
    run_dir = output_dir or settings.runs_dir / f"{ts}_{slug}"
    _save_result(result, run_dir)

    if generate_report:
        from quantlab.trading_lab.report import generate_trading_report

        generate_trading_report(result, run_dir / "report.html")

    logger.info("Saved active trading run to %s", run_dir)
    return result
