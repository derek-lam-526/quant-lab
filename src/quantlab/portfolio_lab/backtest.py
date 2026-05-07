"""
Vectorised portfolio backtester.

Design:
  1. Load a price matrix (wide format: timestamp | SPY | QQQ | BND | ...)
  2. At each rebalance date, call allocation_model.fit(window_prices) → weights
  3. Simulate daily portfolio value accounting for:
     - weight drift between rebalances
     - transaction costs on rebalance trades
     - cash handling
  4. Return a BacktestResult with full equity curve, weight history, trades
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from quantlab.portfolio_lab.allocations import AllocationModel
from quantlab.portfolio_lab.metrics import compute_summary

logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    """All parameters for a single portfolio backtest."""
    name: str
    symbols: list[str]
    start_date: str                          # "YYYY-MM-DD"
    end_date: str | None = None             # None = use all available data
    initial_capital: float = 100_000.0
    rebalance_frequency: str = "monthly"     # "daily" | "weekly" | "monthly" | "quarterly" | "annual"
    allocation_lookback: int = 120           # bars fed to allocation model
    slippage_bps: float = 5.0               # basis points per trade leg
    commission_pct: float = 0.0             # commission as fraction of trade value
    min_rebalance_drift: float = 0.0        # rebalance only if any weight drifts > X (0 = always)
    benchmark: str = "SPY"
    risk_free_rate: float = 0.04            # annual, used in Sharpe/Sortino
    layer: str = "bronze"                   # data lake layer used for source prices
    price_col: str = "adjusted_close"       # source price column used for the price matrix


@dataclass
class BacktestResult:
    """Full output of a portfolio backtest."""
    config: BacktestConfig
    model_name: str
    equity_curve: pl.DataFrame             # timestamp, portfolio_value, benchmark_value
    weight_history: pl.DataFrame           # timestamp, symbol, weight
    trades: pl.DataFrame                   # timestamp, symbol, direction, quantity, value, cost
    returns: pl.DataFrame                  # timestamp, daily_return, benchmark_return
    metrics: dict                          # summary stats
    turnover_history: pl.DataFrame = field(default_factory=pl.DataFrame)
    cost_history: pl.DataFrame = field(default_factory=pl.DataFrame)
    rolling_metrics: pl.DataFrame = field(default_factory=pl.DataFrame)
    regime_history: pl.DataFrame = field(default_factory=pl.DataFrame)
    contribution: pl.DataFrame = field(default_factory=pl.DataFrame)
    rebalance_dates: list[date] = field(default_factory=list)
    price_matrix: pl.DataFrame = field(default_factory=pl.DataFrame)
    model_params: dict = field(default_factory=dict)


# ── Rebalance schedule ─────────────────────────────────────────────────────────

def _rebalance_mask(dates: pl.Series, frequency: str) -> pl.Series:
    """Return a boolean mask: True on days we should rebalance."""
    df = pl.DataFrame({"date": dates})

    if frequency == "daily":
        return pl.Series([True] * len(dates))

    elif frequency == "weekly":
        # First trading day of each ISO week
        return (
            df.with_columns(pl.col("date").dt.week().alias("week"))
            .with_columns(pl.col("week").shift(1).alias("prev_week"))
            .select((pl.col("week") != pl.col("prev_week")).fill_null(True).alias("rebal"))
            ["rebal"]
        )

    elif frequency == "monthly":
        return (
            df.with_columns(pl.col("date").dt.month().alias("month"))
            .with_columns(pl.col("month").shift(1).alias("prev_month"))
            .select((pl.col("month") != pl.col("prev_month")).fill_null(True).alias("rebal"))
            ["rebal"]
        )

    elif frequency == "quarterly":
        return (
            df.with_columns(pl.col("date").dt.quarter().alias("quarter"))
            .with_columns(pl.col("quarter").shift(1).alias("prev_quarter"))
            .select((pl.col("quarter") != pl.col("prev_quarter")).fill_null(True).alias("rebal"))
            ["rebal"]
        )

    elif frequency == "annual":
        return (
            df.with_columns(pl.col("date").dt.year().alias("year"))
            .with_columns(pl.col("year").shift(1).alias("prev_year"))
            .select((pl.col("year") != pl.col("prev_year")).fill_null(True).alias("rebal"))
            ["rebal"]
        )

    raise ValueError(f"Unknown rebalance frequency: {frequency}")


# ── Main backtester ────────────────────────────────────────────────────────────

class PortfolioBacktester:
    """Vectorised portfolio backtester with transaction costs."""

    def __init__(self, price_matrix: pl.DataFrame) -> None:
        """
        price_matrix: wide DataFrame with 'timestamp' column + one column per symbol.
        """
        self._prices = price_matrix.sort("timestamp")

    def run(self, config: BacktestConfig, model: AllocationModel) -> BacktestResult:
        """Execute the backtest and return a full BacktestResult."""
        logger.info(f"[Backtest] Running '{config.name}' with model={model.name}")

        # ── Slice to date range ──────────────────────────────────────────────
        prices = self._prices
        if config.start_date:
            prices = prices.filter(pl.col("timestamp") >= pl.lit(config.start_date).str.to_datetime())
        if config.end_date:
            prices = prices.filter(pl.col("timestamp") <= pl.lit(config.end_date).str.to_datetime())

        # Keep investable assets and the benchmark as separate concepts. The
        # benchmark may be outside the tradable universe, so do not drop it here.
        cols_available = [c for c in config.symbols if c in prices.columns]
        missing = [c for c in config.symbols if c not in prices.columns]
        if missing:
            logger.warning(f"[Backtest] Symbols not in price matrix: {missing}")
        benchmark_candidates = [config.benchmark, config.benchmark.upper()]
        bench_col = next((c for c in benchmark_candidates if c in prices.columns), None)
        if bench_col is None:
            raise ValueError(
                f"Benchmark '{config.benchmark}' not found in price matrix. "
                "Load benchmark data or choose a benchmark present in the data."
            )
        selected_cols = list(dict.fromkeys(cols_available + [bench_col]))
        prices = prices.select(["timestamp"] + selected_cols)

        # Forward-fill missing prices (handles assets with later start dates like SGOV)
        # then drop any rows that are *still* null (i.e. before any asset has data at all)
        prices = prices.with_columns([
            pl.col(c).forward_fill() for c in selected_cols
        ]).drop_nulls()

        n_bars = len(prices)
        n_assets = len(cols_available)
        if n_bars < 2 or n_assets == 0:
            raise ValueError(f"Insufficient price data for backtest: {n_bars} bars, {n_assets} assets")

        # ── Price arrays ─────────────────────────────────────────────────────
        price_arr = prices.select(cols_available).to_numpy().astype(float)  # (T, N)
        timestamps = prices["timestamp"].to_list()
        dates = pl.Series([t.date() if hasattr(t, "date") else t for t in timestamps])

        # ── Rebalance schedule ───────────────────────────────────────────────
        rebal_mask = _rebalance_mask(dates, config.rebalance_frequency).to_numpy()
        rebal_mask[0] = True  # Always rebalance on first day

        # ── Benchmark ────────────────────────────────────────────────────────
        bench_prices = prices[bench_col].to_numpy().astype(float)
        bench_equity = bench_prices / bench_prices[0] * config.initial_capital

        # ── Main simulation loop ─────────────────────────────────────────────
        portfolio_value = np.zeros(n_bars)
        holdings = np.zeros(n_assets)       # shares held
        cash = config.initial_capital
        current_weights = np.zeros(n_assets)
        holdings_history = np.zeros((n_bars, n_assets))
        weight_history_arr = np.zeros((n_bars, n_assets))
        turnover_arr = np.zeros(n_bars)
        cost_arr = np.zeros(n_bars)

        weight_records = []
        trade_records = []
        regime_records = []

        for t in range(n_bars):
            p = price_arr[t]

            # Mark-to-market
            portfolio_value[t] = cash + np.sum(holdings * p)

            if rebal_mask[t] and t > 0:
                # Check drift threshold
                total_val = portfolio_value[t]
                if total_val <= 0:
                    continue

                market_weights = (holdings * p) / total_val
                drift = np.max(np.abs(market_weights - current_weights))

                if drift < config.min_rebalance_drift and t > 0:
                    weight_records.append((timestamps[t], dict(zip(cols_available, market_weights.tolist()))))
                    continue

            # ── Rebalance ────────────────────────────────────────────────────
            if rebal_mask[t]:
                # Feed allocation model a window of prices ending at t
                window_start = max(0, t - config.allocation_lookback)
                window_prices = prices.select(["timestamp"] + cols_available)[window_start : t + 1]
                regime_window_prices = prices.select(["timestamp"] + selected_cols)[window_start : t + 1]
                active_regime = None
                active_model = model
                if hasattr(model, "regime_detector"):
                    try:
                        active_regime = model.regime_detector.get_regime(regime_window_prices)
                        if hasattr(model, "regime_models") and hasattr(model, "default_model"):
                            active_model = model.regime_models.get(
                                active_regime,
                                model.regime_models[model.default_model],
                            )
                    except Exception:
                        active_regime = None

                try:
                    new_weights_dict = active_model.fit(window_prices)
                except Exception as e:
                    logger.error(f"[Backtest] Model error at {timestamps[t]}: {e}")
                    new_weights_dict = {c: 1.0 / n_assets for c in cols_available}

                new_weights = np.array([new_weights_dict.get(c, 0.0) for c in cols_available])
                new_weights = np.clip(new_weights, 0, None)
                total_w = new_weights.sum()
                if total_w > 0:
                    new_weights /= total_w

                current_weights = new_weights
                total_val = portfolio_value[t]

                # Compute target shares
                target_values = new_weights * total_val
                target_shares = target_values / np.where(p > 0, p, 1.0)
                delta_shares = target_shares - holdings

                # Apply costs
                trade_values = np.abs(delta_shares * p)
                slippage = trade_values * (config.slippage_bps / 10_000)
                commission = trade_values * config.commission_pct
                total_cost = slippage + commission

                holdings = target_shares
                cash = 0.0  # fully invested (cost taken from portfolio value approx)
                # Subtract costs from subsequent value
                total_cost_sum = total_cost.sum()
                turnover_arr[t] = float(np.sum(trade_values) / total_val) if total_val > 0 else 0.0
                cost_arr[t] = float(total_cost_sum)
                portfolio_value[t] = max(portfolio_value[t] - total_cost_sum, 1.0)

                weight_records.append((timestamps[t], dict(zip(cols_available, new_weights.tolist()))))
                if active_regime is not None:
                    regime_records.append({
                        "timestamp": timestamps[t],
                        "regime": active_regime,
                        "model": getattr(model, "name", type(model).__name__),
                    })

                # Record non-zero trades
                for i, (sym, ds, tv, tc) in enumerate(
                    zip(cols_available, delta_shares, trade_values, total_cost)
                ):
                    if abs(ds) > 1e-6:
                        trade_records.append({
                            "timestamp": timestamps[t],
                            "symbol": sym,
                            "direction": "buy" if ds > 0 else "sell",
                            "delta_shares": float(ds),
                            "trade_value": float(tv),
                            "cost": float(tc),
                        })

            # Store end-of-bar holdings and realized market weights for reporting.
            holdings_history[t] = holdings
            total_val_after = portfolio_value[t] if portfolio_value[t] > 0 else 1.0
            weight_history_arr[t] = (holdings * p) / total_val_after

        # ── Build output DataFrames ───────────────────────────────────────────
        equity_df = pl.DataFrame({
            "timestamp": timestamps,
            "portfolio_value": portfolio_value.tolist(),
            "benchmark_value": bench_equity.tolist(),
        })

        ret_arr = np.diff(portfolio_value) / portfolio_value[:-1]
        bench_ret_arr = np.diff(bench_equity) / bench_equity[:-1]
        returns_df = pl.DataFrame({
            "timestamp": timestamps[1:],
            "daily_return": ret_arr.tolist(),
            "benchmark_return": bench_ret_arr.tolist(),
        })

        # Weight history - daily realized weights for full report fidelity.
        wt_rows = []
        for t, ts in enumerate(timestamps):
            for i, sym in enumerate(cols_available):
                wt_rows.append({"timestamp": ts, "symbol": sym, "weight": float(weight_history_arr[t, i])})
        weight_df = pl.DataFrame(wt_rows) if wt_rows else pl.DataFrame(
            schema={"timestamp": pl.Datetime, "symbol": pl.Utf8, "weight": pl.Float64}
        )

        trades_df = pl.DataFrame(trade_records) if trade_records else pl.DataFrame(
            schema={
                "timestamp": pl.Datetime, "symbol": pl.Utf8, "direction": pl.Utf8,
                "delta_shares": pl.Float64, "trade_value": pl.Float64, "cost": pl.Float64,
            }
        )

        # ── Metrics ───────────────────────────────────────────────────────────
        metrics = compute_summary(
            equity=pl.Series(portfolio_value),
            returns=pl.Series(ret_arr),
            risk_free_rate=config.risk_free_rate,
            label=config.name,
            benchmark_returns=pl.Series(bench_ret_arr),
        )
        bench_metrics = compute_summary(
            equity=pl.Series(bench_equity),
            returns=pl.Series(bench_ret_arr),
            risk_free_rate=config.risk_free_rate,
            label=f"{config.benchmark} (benchmark)",
            benchmark_returns=pl.Series(bench_ret_arr),
        )
        metrics["benchmark"] = bench_metrics
        metrics["benchmark_total_return_pct"] = bench_metrics["total_return_pct"]
        metrics["benchmark_cagr_pct"] = bench_metrics["cagr_pct"]
        metrics["excess_return_pct"] = round(
            metrics["total_return_pct"] - bench_metrics["total_return_pct"], 2
        )
        metrics["excess_cagr_pct"] = round(metrics["cagr_pct"] - bench_metrics["cagr_pct"], 2)

        rebal_dates = [dates[t] for t in range(n_bars) if rebal_mask[t]]

        turnover_df = pl.DataFrame({
            "timestamp": timestamps,
            "turnover": turnover_arr.tolist(),
        })
        cost_df = pl.DataFrame({
            "timestamp": timestamps,
            "cost": cost_arr.tolist(),
            "cost_pct_of_equity": (cost_arr / np.maximum(portfolio_value, 1.0)).tolist(),
        })

        rolling_df = _compute_rolling_metrics(
            timestamps=timestamps[1:],
            returns=ret_arr,
            benchmark_returns=bench_ret_arr,
            risk_free_rate=config.risk_free_rate,
        )
        regime_df = pl.DataFrame(regime_records) if regime_records else pl.DataFrame(
            schema={"timestamp": pl.Datetime, "regime": pl.Utf8, "model": pl.Utf8}
        )
        contribution_df = _compute_contribution(
            symbols=cols_available,
            weights=weight_history_arr[:-1],
            price_returns=np.diff(price_arr, axis=0) / price_arr[:-1],
            trades=trades_df,
        )
        metrics.update(_compute_portfolio_management_metrics(
            weights=weight_history_arr,
            price_returns=np.diff(price_arr, axis=0) / price_arr[:-1],
            portfolio_returns=ret_arr,
            turnover=turnover_arr,
            costs=cost_arr,
            initial_capital=config.initial_capital,
        ))

        logger.info(
            f"[Backtest] Done: CAGR={metrics['cagr_pct']:.1f}% "
            f"Sharpe={metrics['sharpe']:.2f} MaxDD={metrics['max_drawdown_pct']:.1f}%"
        )

        return BacktestResult(
            config=config,
            model_name=model.name,
            equity_curve=equity_df,
            weight_history=weight_df,
            trades=trades_df,
            returns=returns_df,
            metrics=metrics,
            turnover_history=turnover_df,
            cost_history=cost_df,
            rolling_metrics=rolling_df,
            regime_history=regime_df,
            contribution=contribution_df,
            rebalance_dates=rebal_dates,
            price_matrix=prices,
            model_params=_extract_model_params(model),
        )


def _extract_model_params(model: AllocationModel) -> dict:
    """Capture JSON-friendly model settings needed for run replay."""
    params: dict = {}
    for attr in (
        "lookback",
        "top_k",
        "equal_weight_winners",
        "max_weight",
        "min_weight",
        "target_vol",
        "max_leverage",
        "move_to_cash",
        "default_model",
    ):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if isinstance(value, (str, int, float, bool)) or value is None:
                params[attr] = value

    if hasattr(model, "_weights"):
        params["weights"] = dict(getattr(model, "_weights"))
    if hasattr(model, "benchmark"):
        params["benchmark"] = getattr(model, "benchmark")
    if hasattr(model, "regime_detector") and hasattr(model.regime_detector, "benchmark"):
        params["benchmark"] = model.regime_detector.benchmark
    if hasattr(model, "core_model"):
        params["core_model"] = {
            "name": model.core_model.name,
            "params": _extract_model_params(model.core_model),
        }
    if hasattr(model, "regime_models"):
        params["regime_models"] = {
            key: {"name": value.name, "params": _extract_model_params(value)}
            for key, value in model.regime_models.items()
        }
    return params


def _compute_rolling_metrics(
    timestamps: list,
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    risk_free_rate: float,
    window: int = 126,
) -> pl.DataFrame:
    """Compute rolling report metrics for the portfolio report."""
    if len(returns) == 0:
        return pl.DataFrame(schema={
            "timestamp": pl.Datetime,
            "rolling_vol": pl.Float64,
            "rolling_sharpe": pl.Float64,
            "rolling_beta": pl.Float64,
        })
    w = min(window, max(20, len(returns) // 4)) if len(returns) >= 40 else 20
    vol = np.full(len(returns), np.nan)
    sharpe = np.full(len(returns), np.nan)
    beta = np.full(len(returns), np.nan)
    daily_rf = risk_free_rate / 252
    for idx in range(w - 1, len(returns)):
        r = returns[idx - w + 1 : idx + 1]
        b = benchmark_returns[idx - w + 1 : idx + 1]
        std = np.std(r, ddof=1)
        if std > 0:
            vol[idx] = std * np.sqrt(252)
            sharpe[idx] = np.mean(r - daily_rf) / std * np.sqrt(252)
        var_b = np.var(b, ddof=1)
        if var_b > 0:
            beta[idx] = np.cov(r, b)[0, 1] / var_b
    return pl.DataFrame({
        "timestamp": timestamps,
        "rolling_vol": vol.tolist(),
        "rolling_sharpe": sharpe.tolist(),
        "rolling_beta": beta.tolist(),
    })


def _compute_contribution(
    symbols: list[str],
    weights: np.ndarray,
    price_returns: np.ndarray,
    trades: pl.DataFrame,
) -> pl.DataFrame:
    """Estimate return, risk, turnover, and cost contribution by asset."""
    rows = []
    if len(price_returns) == 0:
        return pl.DataFrame(schema={
            "symbol": pl.Utf8,
            "average_weight": pl.Float64,
            "maximum_weight": pl.Float64,
            "minimum_weight": pl.Float64,
            "time_held_pct": pl.Float64,
            "asset_return": pl.Float64,
            "return_contribution": pl.Float64,
            "risk_contribution_proxy": pl.Float64,
            "turnover": pl.Float64,
            "cost": pl.Float64,
        })
    asset_contrib = weights * price_returns
    total_var = float(np.var(np.sum(asset_contrib, axis=1), ddof=1)) if len(asset_contrib) > 1 else 0.0
    for idx, sym in enumerate(symbols):
        sym_trades = trades.filter(pl.col("symbol") == sym) if not trades.is_empty() else trades
        turnover = float(sym_trades["trade_value"].sum()) if not sym_trades.is_empty() else 0.0
        cost = float(sym_trades["cost"].sum()) if not sym_trades.is_empty() else 0.0
        cov = float(np.cov(asset_contrib[:, idx], np.sum(asset_contrib, axis=1))[0, 1]) if len(asset_contrib) > 1 else 0.0
        rows.append({
            "symbol": sym,
            "average_weight": float(np.mean(weights[:, idx])),
            "maximum_weight": float(np.max(weights[:, idx])),
            "minimum_weight": float(np.min(weights[:, idx])),
            "time_held_pct": float(np.mean(weights[:, idx] > 0.0001)),
            "asset_return": float(np.prod(1 + price_returns[:, idx]) - 1),
            "return_contribution": float(np.sum(asset_contrib[:, idx])),
            "risk_contribution_proxy": cov / total_var if total_var > 0 else 0.0,
            "turnover": turnover,
            "cost": cost,
        })
    return pl.DataFrame(rows)


def _compute_portfolio_management_metrics(
    weights: np.ndarray,
    price_returns: np.ndarray,
    portfolio_returns: np.ndarray,
    turnover: np.ndarray,
    costs: np.ndarray,
    initial_capital: float,
) -> dict[str, float | int]:
    """Compute allocation, diversification, and rebalancing diagnostics."""
    out: dict[str, float | int] = {
        "effective_holdings": 0.0,
        "hhi": 0.0,
        "top_1_concentration_pct": 0.0,
        "top_3_concentration_pct": 0.0,
        "diversification_ratio": 0.0,
        "total_turnover_pct": 0.0,
        "average_rebalance_size_pct": 0.0,
        "executed_rebalance_count": 0,
        "total_rebalance_cost": 0.0,
        "rebalance_cost_pct": 0.0,
        "cash_drag_pct": 0.0,
    }
    if len(weights) == 0:
        return out

    rebalance_turnover = turnover.copy()
    rebalance_costs = costs.copy()
    if len(rebalance_turnover) > 0:
        rebalance_turnover[0] = 0.0
        rebalance_costs[0] = 0.0
    out["total_turnover_pct"] = round(float(np.sum(rebalance_turnover)) * 100, 2)
    out["executed_rebalance_count"] = int(np.sum(rebalance_turnover > 0))
    out["total_rebalance_cost"] = round(float(np.sum(rebalance_costs)), 2)

    avg_weights = np.mean(weights, axis=0)
    avg_weights = np.clip(avg_weights, 0, None)
    total_avg_weight = float(np.sum(avg_weights))
    if total_avg_weight > 0:
        avg_weights = avg_weights / total_avg_weight
    hhi = float(np.sum(avg_weights ** 2))
    sorted_weights = np.sort(avg_weights)[::-1]
    out["hhi"] = round(hhi, 4)
    out["effective_holdings"] = round(1 / hhi, 2) if hhi > 0 else 0.0
    out["top_1_concentration_pct"] = round(float(sorted_weights[:1].sum()) * 100, 2)
    out["top_3_concentration_pct"] = round(float(sorted_weights[:3].sum()) * 100, 2)

    nonzero_turnover = rebalance_turnover[rebalance_turnover > 0]
    if len(nonzero_turnover) > 0:
        out["average_rebalance_size_pct"] = round(float(np.mean(nonzero_turnover)) * 100, 2)
    if initial_capital > 0:
        out["rebalance_cost_pct"] = round(float(np.sum(rebalance_costs)) / initial_capital * 100, 3)

    if len(price_returns) > 1 and len(portfolio_returns) > 1:
        asset_vols = np.std(price_returns, axis=0, ddof=1) * np.sqrt(252)
        portfolio_vol = float(np.std(portfolio_returns, ddof=1) * np.sqrt(252))
        weighted_asset_vol = float(np.sum(avg_weights * asset_vols))
        if portfolio_vol > 0:
            out["diversification_ratio"] = round(weighted_asset_vol / portfolio_vol, 3)

    return out
