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
from quantlab.run_ids import short_run_id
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
    strategy_description: str = ""
    strategy_rules: list[str] | None = None
    strategy_parameters: dict[str, Any] | None = None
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


def _max_consecutive_losses(trade_returns: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in trade_returns:
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _worst_month(timestamps: list[Any], returns: np.ndarray) -> float:
    monthly: dict[tuple[int, int], float] = {}
    for ts, ret in zip(timestamps, returns):
        key = (ts.year, ts.month)
        monthly[key] = (1 + monthly.get(key, 0.0)) * (1 + float(ret)) - 1
    return min(monthly.values()) if monthly else 0.0


def _signal_quality_metrics(
    timestamps: list[Any],
    signal_arr: np.ndarray,
    asset_returns: np.ndarray,
    trades: pl.DataFrame,
) -> tuple[float, int]:
    hits = 0
    tested = 0
    previous = np.zeros(signal_arr.shape[1])
    for t_idx in range(len(signal_arr) - 1):
        current = signal_arr[t_idx]
        changed = np.sign(current) != np.sign(previous)
        active = np.abs(current) > 1e-8
        entries = changed & active
        for s_idx in np.where(entries)[0]:
            expected_direction = np.sign(current[s_idx])
            realized = asset_returns[t_idx + 1, s_idx]
            if realized == 0:
                continue
            tested += 1
            if expected_direction * realized > 0:
                hits += 1
        previous = current

    whipsaw_count = 0
    if not trades.is_empty():
        whipsaw_count = len(
            trades.filter(
                (pl.col("exit_reason") == "reversal")
                & (pl.col("gross_return") < 0)
            )
        )
    return (hits / tested if tested else 0.0), whipsaw_count


def _trading_metric_catalog(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the 50 trading investigation metrics with diagnostic labels."""
    definitions = [
        ("Total Return", "total_return_pct", "pct", "Overall strategy result", True),
        ("CAGR", "cagr_pct", "pct", "Annualized return", False),
        ("Benchmark Return", "benchmark_return_pct", "pct", "Whether strategy beats passive benchmark", False),
        ("Excess Return", "excess_return_pct", "pct", "Strategy return minus benchmark return", False),
        ("Annualized Volatility", "annualised_vol_pct", "pct", "Return instability", False),
        ("Downside Volatility", "downside_vol_pct", "pct", "Bad volatility only", False),
        ("Sharpe Ratio", "sharpe", "num", "Return per unit total risk", True),
        ("Sortino Ratio", "sortino", "num", "Return per unit downside risk", True),
        ("Calmar Ratio", "calmar", "num", "Return relative to max drawdown", True),
        ("Max Drawdown", "max_drawdown_pct", "pct", "Worst peak-to-trough loss", True),
        ("Average Drawdown", "average_drawdown_pct", "pct", "Typical underwater depth", False),
        ("Max Drawdown Duration", "max_drawdown_duration_days", "bars", "Longest recovery pain", True),
        ("Current Drawdown", "current_drawdown_pct", "pct", "Current underwater state", False),
        ("Worst Day", "worst_day_pct", "pct", "Single-day tail loss", False),
        ("Worst Month", "worst_month_pct", "pct", "Monthly tail loss", False),
        ("Skewness", "skewness", "num", "Whether returns are crash-prone or lottery-like", False),
        ("Kurtosis", "kurtosis", "num", "Fat-tail behaviour", False),
        ("VaR", "var_95_pct", "pct", "Estimated loss threshold", False),
        ("CVaR / Expected Shortfall", "cvar_95_pct", "pct", "Average loss in the tail", False),
        ("Ulcer Index", "ulcer_index_pct", "pct", "Depth and persistence of drawdowns", False),
        ("Alpha", "alpha_pct", "pct", "Return unexplained by benchmark exposure", True),
        ("Beta", "beta", "num", "Market sensitivity", True),
        ("Correlation to Benchmark", "correlation_to_benchmark", "num", "Similarity to benchmark", False),
        ("Tracking Error", "tracking_error_pct", "pct", "Active-return volatility", False),
        ("Information Ratio", "information_ratio", "num", "Excess return per unit active risk", True),
        ("Up-Capture Ratio", "up_capture_pct", "pct", "Participation in rising benchmark periods", True),
        ("Down-Capture Ratio", "down_capture_pct", "pct", "Participation in falling benchmark periods", True),
        ("Number of Trades", "trade_count", "int", "Strategy activity", False),
        ("Number of Fills", "fill_count", "int", "Execution activity", False),
        ("Fills per Trade", "fills_per_trade", "num", "Partial-fill / execution complexity", False),
        ("Win Rate", "trade_win_rate_pct", "pct", "Percentage of profitable trades", False),
        ("Average Winner", "average_winner_pct", "pct", "Typical winning trade size", False),
        ("Average Loser", "average_loser_pct", "pct", "Typical losing trade size", False),
        ("Payoff Ratio", "payoff_ratio", "num", "Average winner divided by average loser", True),
        ("Profit Factor", "trade_profit_factor", "num", "Gross profit divided by gross loss", True),
        ("Expectancy per Trade", "expectancy_per_trade_pct", "pct", "Average expected P&L per trade", True),
        ("Median Trade Return", "median_trade_return_pct", "pct", "Typical trade outcome", False),
        ("Largest Winner", "largest_winner_pct", "pct", "Best trade", False),
        ("Largest Loser", "largest_loser_pct", "pct", "Worst trade", False),
        ("Consecutive Losses", "max_consecutive_losses", "int", "Losing-streak risk", False),
        ("Average Holding Period", "average_holding_period_bars", "bars", "Whether strategy is short/medium/long-term", True),
        ("Trade Return Std Dev", "trade_return_std_pct", "pct", "Dispersion of trade outcomes", False),
        ("Gross Return before Costs", "gross_total_return_pct", "pct", "Raw signal performance", True),
        ("Net Return after Costs", "net_total_return_pct", "pct", "Realistic strategy performance", True),
        ("Total Cost Drag", "total_cost_drag_pct", "pct", "How much return costs remove", True),
        ("Cost per Trade", "cost_per_trade", "currency", "Execution friction per trade", False),
        ("Turnover", "total_turnover", "num", "How aggressively the strategy reallocates", True),
        ("Exposure %", "exposure_pct", "pct", "Percentage of time capital is invested", False),
        ("Signal Hit Rate", "signal_hit_rate_pct", "pct", "Whether entries predict correct direction", True),
        ("Whipsaw Count", "whipsaw_count", "int", "How often the signal flips unprofitably", True),
    ]
    return [
        {
            "rank": idx,
            "metric": name,
            "key": key,
            "value": metrics.get(key),
            "format": fmt,
            "diagnosis": diagnosis,
            "priority": priority,
        }
        for idx, (name, key, fmt, diagnosis, priority) in enumerate(definitions, start=1)
    ]


def _null_trade_reference_metrics(metrics: dict[str, Any]) -> None:
    for key in [
        "trade_count",
        "fill_count",
        "fills_per_trade",
        "trade_win_rate_pct",
        "average_winner_pct",
        "average_loser_pct",
        "payoff_ratio",
        "trade_profit_factor",
        "expectancy_per_trade_pct",
        "median_trade_return_pct",
        "largest_winner_pct",
        "largest_loser_pct",
        "max_consecutive_losses",
        "average_holding_period_bars",
        "trade_return_std_pct",
        "cost_per_trade",
        "signal_hit_rate_pct",
        "whipsaw_count",
    ]:
        metrics[key] = None


def _compute_trading_investigation_metrics(
    metrics: dict[str, Any],
    timestamps: list[Any],
    equity: np.ndarray,
    bench_equity: np.ndarray,
    net_returns: np.ndarray,
    gross_returns: np.ndarray,
    bench_returns: np.ndarray,
    fee_returns: np.ndarray,
    turnover: np.ndarray,
    signal_arr: np.ndarray,
    asset_returns: np.ndarray,
    trades: pl.DataFrame,
    fills: pl.DataFrame,
    exposures: pl.DataFrame,
) -> None:
    """Add trading-strategy diagnostics beyond portfolio-style summary metrics."""
    peak = np.maximum.accumulate(equity)
    drawdowns = equity / peak - 1.0
    downside = net_returns[net_returns < 0]
    active = net_returns - bench_returns
    tracking_std = np.std(active, ddof=1) if len(active) > 1 else 0.0
    bench_std = np.std(bench_returns, ddof=1) if len(bench_returns) > 1 else 0.0

    trade_returns = (
        np.array(trades["gross_return"].to_list(), dtype=float)
        if not trades.is_empty()
        else np.array([], dtype=float)
    )
    winners = trade_returns[trade_returns > 0]
    losers = trade_returns[trade_returns < 0]
    gross_profit = float(np.sum(winners)) if len(winners) else 0.0
    gross_loss = float(abs(np.sum(losers))) if len(losers) else 0.0
    avg_winner = float(np.mean(winners)) if len(winners) else 0.0
    avg_loser = float(np.mean(losers)) if len(losers) else 0.0
    total_cost_amount = float(fills["cost"].sum()) if not fills.is_empty() else 0.0
    signal_hit_rate, whipsaw_count = _signal_quality_metrics(
        timestamps=timestamps,
        signal_arr=signal_arr,
        asset_returns=asset_returns,
        trades=trades,
    )

    metrics.update({
        "benchmark_return_pct": round((bench_equity[-1] / bench_equity[0] - 1.0) * 100, 2) if len(bench_equity) > 1 else 0.0,
        "excess_return_pct": round(metrics.get("total_return_pct", 0.0) - metrics.get("benchmark", {}).get("total_return_pct", 0.0), 2),
        "downside_vol_pct": round(float(np.std(downside, ddof=1) * np.sqrt(252) * 100) if len(downside) > 1 else 0.0, 2),
        "average_drawdown_pct": round(float(np.mean(drawdowns[drawdowns < 0]) * 100) if np.any(drawdowns < 0) else 0.0, 2),
        "current_drawdown_pct": round(float(drawdowns[-1] * 100) if len(drawdowns) else 0.0, 2),
        "worst_month_pct": round(_worst_month(timestamps, net_returns) * 100, 2),
        "ulcer_index_pct": round(float(np.sqrt(np.mean(np.square(np.minimum(drawdowns, 0.0)))) * 100) if len(drawdowns) else 0.0, 2),
        "correlation_to_benchmark": round(float(np.corrcoef(net_returns, bench_returns)[0, 1]) if len(net_returns) > 1 and bench_std > 0 else 0.0, 3),
        "tracking_error_pct": round(float(tracking_std * np.sqrt(252) * 100) if tracking_std > 0 else 0.0, 2),
        "information_ratio": round(float(np.mean(active) / tracking_std * np.sqrt(252)) if tracking_std > 0 else 0.0, 3),
        "fills_per_trade": round(float(len(fills) / len(trades)) if len(trades) else 0.0, 2),
        "trade_win_rate_pct": round(float(len(winners) / len(trade_returns) * 100) if len(trade_returns) else 0.0, 2),
        "average_winner_pct": round(avg_winner * 100, 2),
        "average_loser_pct": round(avg_loser * 100, 2),
        "payoff_ratio": round(float(avg_winner / abs(avg_loser)) if avg_loser < 0 else 0.0, 3),
        "trade_profit_factor": round(float(gross_profit / gross_loss) if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0), 3),
        "expectancy_per_trade_pct": round(float(np.mean(trade_returns) * 100) if len(trade_returns) else 0.0, 2),
        "median_trade_return_pct": round(float(np.median(trade_returns) * 100) if len(trade_returns) else 0.0, 2),
        "largest_winner_pct": round(float(np.max(trade_returns) * 100) if len(trade_returns) else 0.0, 2),
        "largest_loser_pct": round(float(np.min(trade_returns) * 100) if len(trade_returns) else 0.0, 2),
        "max_consecutive_losses": _max_consecutive_losses(trade_returns),
        "average_holding_period_bars": round(float(trades["holding_period_bars"].mean()) if not trades.is_empty() else 0.0, 2),
        "trade_return_std_pct": round(float(np.std(trade_returns, ddof=1) * 100) if len(trade_returns) > 1 else 0.0, 2),
        "gross_total_return_pct": round(float((np.prod(1 + gross_returns) - 1.0) * 100) if len(gross_returns) else 0.0, 2),
        "net_total_return_pct": metrics.get("total_return_pct", 0.0),
        "total_cost_drag_pct": round(float((np.prod(1 + gross_returns) - np.prod(1 + net_returns)) * 100) if len(net_returns) else 0.0, 2),
        "cost_per_trade": round(total_cost_amount / len(trades), 2) if len(trades) else 0.0,
        "average_turnover": round(float(np.mean(turnover)) if len(turnover) else 0.0, 4),
        "exposure_pct": round(float(np.mean(exposures["gross_exposure"].to_numpy() > 1e-8) * 100) if not exposures.is_empty() else 0.0, 2),
        "signal_hit_rate_pct": round(signal_hit_rate * 100, 2),
        "whipsaw_count": whipsaw_count,
    })
    metrics["trading_metric_catalog"] = _trading_metric_catalog(metrics)


def _buy_hold_reference_metrics(
    label: str,
    timestamps: list[Any],
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    initial_capital: float,
    risk_free_rate: float,
) -> dict[str, Any]:
    equity = initial_capital * np.cumprod(1 + returns)
    bench_equity = initial_capital * np.cumprod(1 + benchmark_returns)
    metrics = compute_summary(
        equity=pl.Series(equity),
        returns=pl.Series(returns),
        risk_free_rate=risk_free_rate,
        label=label,
        benchmark_returns=pl.Series(benchmark_returns),
    )
    bench_metrics = compute_summary(
        equity=pl.Series(bench_equity),
        returns=pl.Series(benchmark_returns),
        risk_free_rate=risk_free_rate,
        label="Benchmark",
        benchmark_returns=pl.Series(benchmark_returns),
    )
    metrics["benchmark"] = bench_metrics
    exposures = pl.DataFrame({
        "timestamp": timestamps,
        "gross_exposure": np.ones(len(timestamps)),
    })
    empty_trades = pl.DataFrame(schema={
        "gross_return": pl.Float64,
        "exit_reason": pl.Utf8,
        "holding_period_bars": pl.Int64,
    })
    empty_fills = pl.DataFrame(schema={"cost": pl.Float64})
    _compute_trading_investigation_metrics(
        metrics=metrics,
        timestamps=timestamps,
        equity=equity,
        bench_equity=bench_equity,
        net_returns=returns,
        gross_returns=returns,
        bench_returns=benchmark_returns,
        fee_returns=np.zeros(len(returns)),
        turnover=np.zeros(len(returns)),
        signal_arr=np.zeros((len(returns), 1)),
        asset_returns=returns.reshape(-1, 1),
        trades=empty_trades,
        fills=empty_fills,
        exposures=exposures,
    )
    _null_trade_reference_metrics(metrics)
    metrics["total_turnover"] = 0.0
    metrics["total_cost_pct"] = 0.0
    metrics["total_cost_drag_pct"] = 0.0
    metrics["cost_per_trade"] = None
    metrics["reference_label"] = label
    metrics["trading_metric_catalog"] = _trading_metric_catalog(metrics)
    return metrics


def _reference_metric_catalogs(
    symbols: list[str],
    timestamps: list[Any],
    asset_returns: np.ndarray,
    benchmark_returns: np.ndarray,
    initial_capital: float,
    risk_free_rate: float,
) -> dict[str, list[dict[str, Any]]]:
    references: dict[str, list[dict[str, Any]]] = {}
    references["Benchmark"] = _buy_hold_reference_metrics(
        label="Benchmark",
        timestamps=timestamps,
        returns=benchmark_returns,
        benchmark_returns=benchmark_returns,
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
    )["trading_metric_catalog"]
    for idx, symbol in enumerate(symbols):
        references[f"{symbol} B&H"] = _buy_hold_reference_metrics(
            label=f"{symbol} Buy & Hold",
            timestamps=timestamps,
            returns=asset_returns[:, idx],
            benchmark_returns=benchmark_returns,
            initial_capital=initial_capital,
            risk_free_rate=risk_free_rate,
        )["trading_metric_catalog"]
    return references


def _save_result(result: TradingBacktestResult, run_dir: Path) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    result.run_dir = run_dir

    (run_dir / "config.json").write_text(
        json.dumps(
            {
                **asdict(result.config),
                "short_id": short_run_id("trading", run_dir.name),
                "generated_at": datetime.now().isoformat(),
            },
            indent=2,
            default=str,
        ),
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
    _compute_trading_investigation_metrics(
        metrics=metrics,
        timestamps=timestamps,
        equity=equity,
        bench_equity=bench_equity,
        net_returns=net_returns,
        gross_returns=gross_returns,
        bench_returns=bench_returns,
        fee_returns=fee_returns,
        turnover=turnover,
        signal_arr=signal_arr,
        asset_returns=asset_returns,
        trades=trades_df,
        fills=fills_df,
        exposures=exposures_df,
    )
    metrics["reference_metric_catalogs"] = _reference_metric_catalogs(
        symbols=symbols,
        timestamps=timestamps,
        asset_returns=asset_returns,
        benchmark_returns=bench_returns,
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
    )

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
        strategy_description=strategy.description,
        strategy_rules=strategy.rules,
        strategy_parameters=strategy.parameters,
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
    run_dir = output_dir or settings.trading_runs_dir / f"{ts}_{slug}"
    _save_result(result, run_dir)

    if generate_report:
        from quantlab.trading_lab.report import generate_trading_report

        generate_trading_report(result, run_dir / "report.html")

    logger.info("Saved active trading run to %s", run_dir)
    return result
