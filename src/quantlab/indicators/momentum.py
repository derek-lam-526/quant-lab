"""
Momentum indicators (RSI, MACD, Stochastic).
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import polars as pl

def rsi(column: str | pl.Expr, window: int = 14) -> pl.Expr:
    """Relative Strength Index (RSI)."""
    expr = pl.col(column) if isinstance(column, str) else column
    
    delta = expr.diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0.0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0.0)
    
    avg_gain = gain.ewm_mean(span=window, adjust=False)
    avg_loss = loss.ewm_mean(span=window, adjust=False)
    
    rs = avg_gain / (avg_loss + 1e-8)
    return 100.0 - (100.0 / (1.0 + rs))


def macd(column: str | pl.Expr, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pl.Expr, pl.Expr]:
    """
    Moving Average Convergence Divergence (MACD).
    Returns (macd_line, signal_line).
    """
    expr = pl.col(column) if isinstance(column, str) else column
    
    ema_fast = expr.ewm_mean(span=fast, adjust=False)
    ema_slow = expr.ewm_mean(span=slow, adjust=False)
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm_mean(span=signal, adjust=False)
    
    return macd_line, signal_line


def rate_of_change(column: str | pl.Expr, lookback: int = 10) -> pl.Expr:
    """Rate of Change (ROC) indicator."""
    expr = pl.col(column) if isinstance(column, str) else column
    return (expr / expr.shift(lookback)) - 1


def stochastic_oscillator(high: str, low: str, close: str, window: int = 14, smooth_k: int = 3) -> pl.Expr:
    """Stochastic Oscillator %K line."""
    h_max = pl.col(high).rolling_max(window_size=window)
    l_min = pl.col(low).rolling_min(window_size=window)
    
    k = 100 * (pl.col(close) - l_min) / (h_max - l_min + 1e-8)
    return k.rolling_mean(window_size=smooth_k)
