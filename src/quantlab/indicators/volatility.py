"""
Volatility and risk indicators.
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.indicators._utils import EPSILON, as_expr


def rolling_volatility(column: str | pl.Expr, window: int = 20, annualise: bool = True) -> pl.Expr:
    """
    Rolling standard deviation of returns.
    Assumes `column` is PRICE data, calculates returns internally.
    """
    expr = as_expr(column)
    returns = expr.pct_change()
    
    vol = returns.rolling_std(window_size=window)
    if annualise:
        vol = vol * np.sqrt(252)
        
    return vol


def true_range(high: str, low: str, close: str) -> pl.Expr:
    """True Range for OHLC data."""
    high_expr = pl.col(high)
    low_expr = pl.col(low)
    c_prev = pl.col(close).shift(1)
    
    tr1 = high_expr - low_expr
    tr2 = (high_expr - c_prev).abs()
    tr3 = (low_expr - c_prev).abs()
    
    return pl.max_horizontal([tr1, tr2, tr3])


def average_true_range(high: str, low: str, close: str, window: int = 14) -> pl.Expr:
    """
    Average True Range (ATR).
    Requires High, Low, Close columns.
    """
    tr = true_range(high, low, close)
    
    # ATR is usually a smoothed moving average (RMA/WMA), but an EMA is common
    return tr.ewm_mean(alpha=1 / window, adjust=False)


def normalized_average_true_range(high: str, low: str, close: str, window: int = 14) -> pl.Expr:
    """Average True Range normalized by close price."""
    return average_true_range(high, low, close, window=window) / (pl.col(close) + EPSILON)


def downside_deviation(
    column: str | pl.Expr,
    window: int = 20,
    annualise: bool = True,
    target_return: float = 0.0,
) -> pl.Expr:
    """Rolling downside deviation of simple returns below `target_return`."""
    expr = as_expr(column)
    returns = expr.pct_change()
    downside = (
        pl.when(returns < target_return)
        .then(returns - target_return)
        .otherwise(0.0)
    )
    deviation = downside.pow(2).rolling_mean(window_size=window).sqrt()
    if annualise:
        deviation = deviation * np.sqrt(252)
    return deviation


def ulcer_index(column: str | pl.Expr, window: int = 14) -> pl.Expr:
    """Ulcer Index, expressed in percentage points."""
    expr = as_expr(column)
    rolling_peak = expr.rolling_max(window_size=window)
    drawdown_pct = 100 * ((expr / (rolling_peak + EPSILON)) - 1)
    return drawdown_pct.pow(2).rolling_mean(window_size=window).sqrt()
