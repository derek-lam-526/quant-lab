"""
Portfolio metrics — a single source of truth for all performance statistics.
All functions accept equity curve as a Polars Series or DataFrame column.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

TRADING_DAYS = 252


def _to_numpy(series: pl.Series) -> np.ndarray:
    return series.drop_nulls().to_numpy()


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


# ── Core return stats ──────────────────────────────────────────────────────────

def total_return(equity: pl.Series) -> float:
    """Total return from start to end."""
    vals = _finite(_to_numpy(equity).astype(float))
    if len(vals) < 2:
        return 0.0
    if vals[0] <= 0:
        return 0.0
    return float(vals[-1] / vals[0] - 1)


def cagr(equity: pl.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate."""
    vals = _finite(_to_numpy(equity).astype(float))
    if len(vals) < 2:
        return 0.0
    if vals[0] <= 0 or periods_per_year <= 0:
        return 0.0
    if vals[-1] <= 0:
        return -1.0
    n_years = len(vals) / periods_per_year
    if n_years <= 0:
        return 0.0
    return float((vals[-1] / vals[0]) ** (1 / n_years) - 1)


def annualised_vol(returns: pl.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised volatility of returns."""
    r = _to_numpy(returns)
    if len(r) < 2:
        return 0.0
    return float(np.std(r, ddof=1) * math.sqrt(periods_per_year))


def downside_volatility(returns: pl.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised volatility using only negative return observations."""
    r = _to_numpy(returns)
    downside = r[r < 0]
    if len(downside) < 2:
        return 0.0
    return float(np.std(downside, ddof=1) * math.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pl.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Sharpe ratio."""
    r = _to_numpy(returns)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free_rate / periods_per_year
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * math.sqrt(periods_per_year))


def sortino_ratio(
    returns: pl.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Sortino ratio (downside deviation only)."""
    r = _to_numpy(returns)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf")
    downside_std = np.std(downside, ddof=1)
    if downside_std == 0:
        return 0.0
    return float(np.mean(excess) / downside_std * math.sqrt(periods_per_year))


# ── Drawdown ───────────────────────────────────────────────────────────────────

def max_drawdown(equity: pl.Series) -> float:
    """Maximum drawdown from peak."""
    vals = _to_numpy(equity)
    if len(vals) < 2:
        return 0.0
    peak = np.maximum.accumulate(vals)
    dd = (vals - peak) / peak
    return float(np.min(dd))


def average_drawdown(equity: pl.Series) -> float:
    """Average drawdown while the portfolio is below its running peak."""
    vals = _to_numpy(equity)
    if len(vals) < 2:
        return 0.0
    peak = np.maximum.accumulate(vals)
    dd = (vals - peak) / peak
    underwater = dd[dd < 0]
    return float(np.mean(underwater)) if len(underwater) > 0 else 0.0


def max_drawdown_duration(equity: pl.Series) -> int:
    """Maximum number of periods in drawdown (peak-to-recovery)."""
    vals = _to_numpy(equity)
    peak = np.maximum.accumulate(vals)
    in_dd = vals < peak
    max_dur = 0
    cur_dur = 0
    for flag in in_dd:
        if flag:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            cur_dur = 0
    return int(max_dur)


def calmar_ratio(equity: pl.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """CAGR / |Max Drawdown|."""
    mdd = max_drawdown(equity)
    if mdd == 0:
        return float("inf")
    return float(cagr(equity, periods_per_year) / abs(mdd))


def drawdown_series(equity: pl.Series) -> pl.Series:
    """Return the full drawdown series (fraction from running peak)."""
    vals = _to_numpy(equity)
    peak = np.maximum.accumulate(vals)
    dd = (vals - peak) / peak
    return pl.Series("drawdown", dd)


# ── Risk measures ──────────────────────────────────────────────────────────────

def value_at_risk(returns: pl.Series, confidence: float = 0.95) -> float:
    """Historical VaR at given confidence level (negative = loss)."""
    r = _to_numpy(returns)
    return float(np.percentile(r, (1 - confidence) * 100))


def conditional_var(returns: pl.Series, confidence: float = 0.95) -> float:
    """Expected Shortfall (CVaR) at given confidence level."""
    r = _to_numpy(returns)
    threshold = np.percentile(r, (1 - confidence) * 100)
    tail = r[r <= threshold]
    return float(np.mean(tail)) if len(tail) > 0 else float(threshold)


def skewness(returns: pl.Series) -> float:
    from scipy.stats import skew
    r = _to_numpy(returns)
    return float(skew(r)) if len(r) > 2 else 0.0


def kurtosis(returns: pl.Series) -> float:
    from scipy.stats import kurtosis as kurt
    r = _to_numpy(returns)
    return float(kurt(r)) if len(r) > 2 else 0.0


def win_rate(returns: pl.Series) -> float:
    """Percentage of positive return periods."""
    r = _to_numpy(returns)
    if len(r) == 0:
        return 0.0
    return float(np.sum(r > 0) / len(r))


def profit_factor(returns: pl.Series) -> float:
    """Gross profit divided by gross loss."""
    r = _to_numpy(returns)
    gains = r[r > 0].sum()
    losses = np.abs(r[r < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def best_worst_day(returns: pl.Series) -> tuple[float, float]:
    """Maximum single period gain and loss."""
    r = _to_numpy(returns)
    if len(r) == 0:
        return 0.0, 0.0
    return float(np.max(r)), float(np.min(r))


def ann_return_from_returns(returns: pl.Series, periods_per_year: int = TRADING_DAYS) -> float:
    r = _finite(_to_numpy(returns).astype(float))
    if len(r) < 2 or periods_per_year <= 0:
        return 0.0
    gross = float(np.prod(1 + r))
    if gross <= 0:
        return -1.0
    return float(gross ** (periods_per_year / len(r)) - 1)


def beta(returns: pl.Series, benchmark_returns: pl.Series) -> float:
    r = _to_numpy(returns)
    b = _to_numpy(benchmark_returns)
    if len(r) < 2 or len(b) < 2 or len(r) != len(b):
        return 0.0
    cov = np.cov(r, b)[0, 1]
    var = np.var(b, ddof=1)
    if var == 0:
        return 0.0
    return float(cov / var)


def correlation_to_benchmark(returns: pl.Series, benchmark_returns: pl.Series) -> float:
    r = _to_numpy(returns)
    b = _to_numpy(benchmark_returns)
    if len(r) < 2 or len(b) < 2 or len(r) != len(b):
        return 0.0
    if np.std(r, ddof=1) == 0 or np.std(b, ddof=1) == 0:
        return 0.0
    return float(np.corrcoef(r, b)[0, 1])


def tracking_error(
    returns: pl.Series,
    benchmark_returns: pl.Series,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    r = _to_numpy(returns)
    b = _to_numpy(benchmark_returns)
    if len(r) < 2 or len(b) < 2 or len(r) != len(b):
        return 0.0
    active = r - b
    return float(np.std(active, ddof=1) * math.sqrt(periods_per_year))


def information_ratio(
    returns: pl.Series,
    benchmark_returns: pl.Series,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    r = _to_numpy(returns)
    b = _to_numpy(benchmark_returns)
    if len(r) < 2 or len(b) < 2 or len(r) != len(b):
        return 0.0
    active = r - b
    active_std = np.std(active, ddof=1)
    if active_std == 0:
        return 0.0
    return float(np.mean(active) / active_std * math.sqrt(periods_per_year))


def jensens_alpha(
    returns: pl.Series,
    benchmark_returns: pl.Series,
    risk_free_rate: float = 0.0,
) -> float:
    b = beta(returns, benchmark_returns)
    ann_r = ann_return_from_returns(returns)
    ann_b = ann_return_from_returns(benchmark_returns)
    return float(ann_r - (risk_free_rate + b * (ann_b - risk_free_rate)))


def capture_ratios(returns: pl.Series, benchmark_returns: pl.Series) -> tuple[float, float]:
    r = _to_numpy(returns)
    b = _to_numpy(benchmark_returns)
    if len(r) < 2 or len(b) < 2 or len(r) != len(b):
        return 0.0, 0.0
    
    up_mask = b > 0
    down_mask = b < 0
    
    up_b = b[up_mask]
    up_r = r[up_mask]
    down_b = b[down_mask]
    down_r = r[down_mask]
    
    up_b_mean = np.mean(up_b) if len(up_b) > 0 else 0.0
    down_b_mean = np.mean(down_b) if len(down_b) > 0 else 0.0
    
    up_cap = np.mean(up_r) / up_b_mean if up_b_mean != 0 else 0.0
    down_cap = np.mean(down_r) / down_b_mean if down_b_mean != 0 else 0.0
    
    return float(up_cap), float(down_cap)


# ── Aggregate summary ──────────────────────────────────────────────────────────

def compute_summary(
    equity: pl.Series,
    returns: pl.Series,
    risk_free_rate: float = 0.04,
    label: str = "Strategy",
    benchmark_returns: pl.Series | None = None,
) -> dict:
    """Compute all key metrics and return as a dict."""
    rf = risk_free_rate

    res = {
        "label": label,
        "total_return_pct": round(total_return(equity) * 100, 2),
        "cagr_pct": round(cagr(equity) * 100, 2),
        "annualised_vol_pct": round(annualised_vol(returns) * 100, 2),
        "downside_volatility_pct": round(downside_volatility(returns) * 100, 2),
        "sharpe": round(sharpe_ratio(returns, rf), 3),
        "sortino": round(sortino_ratio(returns, rf), 3),
        "calmar": round(calmar_ratio(equity), 3),
        "max_drawdown_pct": round(max_drawdown(equity) * 100, 2),
        "average_drawdown_pct": round(average_drawdown(equity) * 100, 2),
        "max_drawdown_duration_days": max_drawdown_duration(equity),
        "var_95_pct": round(value_at_risk(returns, 0.95) * 100, 2),
        "cvar_95_pct": round(conditional_var(returns, 0.95) * 100, 2),
        "skewness": round(skewness(returns), 3),
        "kurtosis": round(kurtosis(returns), 3),
        "win_rate_pct": round(win_rate(returns) * 100, 2),
        "profit_factor": round(profit_factor(returns), 2),
        "best_day_pct": round(best_worst_day(returns)[0] * 100, 2),
        "worst_day_pct": round(best_worst_day(returns)[1] * 100, 2),
        "n_bars": len(equity),
    }

    if benchmark_returns is not None:
        res["beta"] = round(beta(returns, benchmark_returns), 3)
        res["alpha_pct"] = round(jensens_alpha(returns, benchmark_returns, rf) * 100, 2)
        res["correlation_to_benchmark"] = round(
            correlation_to_benchmark(returns, benchmark_returns),
            3,
        )
        res["tracking_error_pct"] = round(tracking_error(returns, benchmark_returns) * 100, 2)
        res["information_ratio"] = round(information_ratio(returns, benchmark_returns), 3)
        up, down = capture_ratios(returns, benchmark_returns)
        res["up_capture_pct"] = round(up * 100, 2)
        res["down_capture_pct"] = round(down * 100, 2)
    
    return res
