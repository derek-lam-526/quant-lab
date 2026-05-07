"""
Momentum indicators and oscillators.
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import polars as pl

from quantlab.indicators._utils import EPSILON, as_expr


def rsi(column: str | pl.Expr, window: int = 14) -> pl.Expr:
    """Relative Strength Index (RSI)."""
    expr = as_expr(column)
    
    delta = expr.diff()
    gain = pl.when(delta > 0).then(delta).otherwise(0.0)
    loss = pl.when(delta < 0).then(-delta).otherwise(0.0)
    
    avg_gain = gain.ewm_mean(span=window, adjust=False)
    avg_loss = loss.ewm_mean(span=window, adjust=False)
    
    rs = avg_gain / (avg_loss + EPSILON)
    return 100.0 - (100.0 / (1.0 + rs))


def macd(
    column: str | pl.Expr,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pl.Expr, pl.Expr]:
    """
    Moving Average Convergence Divergence (MACD).
    Returns (macd_line, signal_line).
    """
    expr = as_expr(column)
    
    ema_fast = expr.ewm_mean(span=fast, adjust=False)
    ema_slow = expr.ewm_mean(span=slow, adjust=False)
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm_mean(span=signal, adjust=False)
    
    return macd_line, signal_line


def rate_of_change(column: str | pl.Expr, lookback: int = 10) -> pl.Expr:
    """Rate of Change (ROC) indicator."""
    expr = as_expr(column)
    return (expr / expr.shift(lookback)) - 1


def momentum(column: str | pl.Expr, lookback: int = 10) -> pl.Expr:
    """Price momentum as the difference from `lookback` periods ago."""
    expr = as_expr(column)
    return expr - expr.shift(lookback)


def stochastic_oscillator(
    high: str,
    low: str,
    close: str,
    window: int = 14,
    smooth_k: int = 3,
) -> pl.Expr:
    """Stochastic Oscillator %K line."""
    h_max = pl.col(high).rolling_max(window_size=window)
    l_min = pl.col(low).rolling_min(window_size=window)
    
    k = 100 * (pl.col(close) - l_min) / (h_max - l_min + EPSILON)
    return k.rolling_mean(window_size=smooth_k)


def williams_r(high: str, low: str, close: str, window: int = 14) -> pl.Expr:
    """Williams %R oscillator."""
    h_max = pl.col(high).rolling_max(window_size=window)
    l_min = pl.col(low).rolling_min(window_size=window)
    return -100 * (h_max - pl.col(close)) / (h_max - l_min + EPSILON)


def commodity_channel_index(high: str, low: str, close: str, window: int = 20) -> pl.Expr:
    """Commodity Channel Index (CCI)."""
    typical_price = (pl.col(high) + pl.col(low) + pl.col(close)) / 3
    typical_sma = typical_price.rolling_mean(window_size=window)
    mean_deviation = typical_price.rolling_map(
        lambda values: float((values - values.mean()).abs().mean()),
        window_size=window,
    )
    return (typical_price - typical_sma) / ((0.015 * mean_deviation) + EPSILON)


def true_strength_index(
    column: str | pl.Expr,
    long: int = 25,
    short: int = 13,
) -> pl.Expr:
    """True Strength Index (TSI)."""
    expr = as_expr(column)
    price_change = expr.diff()
    smoothed = price_change.ewm_mean(span=long, adjust=False).ewm_mean(span=short, adjust=False)
    abs_smoothed = (
        price_change.abs()
        .ewm_mean(span=long, adjust=False)
        .ewm_mean(span=short, adjust=False)
    )
    return 100 * smoothed / (abs_smoothed + EPSILON)
