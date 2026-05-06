"""
Trend indicators (SMA, EMA, Bollinger Bands).
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import polars as pl

def sma(column: str | pl.Expr, window: int) -> pl.Expr:
    """Simple Moving Average."""
    expr = pl.col(column) if isinstance(column, str) else column
    return expr.rolling_mean(window_size=window)


def ema(column: str | pl.Expr, span: int) -> pl.Expr:
    """Exponential Moving Average."""
    expr = pl.col(column) if isinstance(column, str) else column
    return expr.ewm_mean(span=span, adjust=False)


def bollinger_bands(column: str | pl.Expr, window: int = 20, num_std: float = 2.0) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """
    Bollinger Bands.
    Returns (lower_band, mid_band, upper_band).
    """
    expr = pl.col(column) if isinstance(column, str) else column
    
    mid_band = sma(expr, window)
    std_dev = expr.rolling_std(window_size=window)
    
    upper_band = mid_band + (std_dev * num_std)
    lower_band = mid_band - (std_dev * num_std)
    
    return lower_band, mid_band, upper_band


def macd_histogram(column: str | pl.Expr, fast: int = 12, slow: int = 26, signal: int = 9) -> pl.Expr:
    """Returns the MACD histogram (MACD line - Signal line)."""
    from quantlab.indicators.momentum import macd
    macd_line, signal_line = macd(column, fast, slow, signal)
    return macd_line - signal_line
