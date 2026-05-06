"""
Volatility indicators (Rolling Vol, ATR).
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import polars as pl
import numpy as np

def rolling_volatility(column: str | pl.Expr, window: int = 20, annualise: bool = True) -> pl.Expr:
    """
    Rolling standard deviation of returns.
    Assumes `column` is PRICE data, calculates returns internally.
    """
    expr = pl.col(column) if isinstance(column, str) else column
    returns = expr.pct_change()
    
    vol = returns.rolling_std(window_size=window)
    if annualise:
        vol = vol * np.sqrt(252)
        
    return vol


def average_true_range(high: str, low: str, close: str, window: int = 14) -> pl.Expr:
    """
    Average True Range (ATR).
    Requires High, Low, Close columns.
    """
    h = pl.col(high)
    l = pl.col(low)
    c_prev = pl.col(close).shift(1)
    
    tr1 = h - l
    tr2 = (h - c_prev).abs()
    tr3 = (l - c_prev).abs()
    
    true_range = pl.max_horizontal([tr1, tr2, tr3])
    
    # ATR is usually a smoothed moving average (RMA/WMA), but an EMA is common
    return true_range.ewm_mean(alpha=1/window, adjust=False)
