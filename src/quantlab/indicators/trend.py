"""
Trend indicators (moving averages, price channels, trend strength).
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import polars as pl

from quantlab.indicators._utils import EPSILON, as_expr


def sma(column: str | pl.Expr, window: int) -> pl.Expr:
    """Simple Moving Average."""
    expr = as_expr(column)
    return expr.rolling_mean(window_size=window)


def ema(column: str | pl.Expr, span: int) -> pl.Expr:
    """Exponential Moving Average."""
    expr = as_expr(column)
    return expr.ewm_mean(span=span, adjust=False)


def wma(column: str | pl.Expr, window: int) -> pl.Expr:
    """Weighted Moving Average with the largest weight on the current value."""
    expr = as_expr(column)
    denominator = window * (window + 1) / 2
    weighted = sum(expr.shift(offset) * (window - offset) for offset in range(window))
    return weighted / denominator


def bollinger_bands(
    column: str | pl.Expr,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """
    Bollinger Bands.
    Returns (lower_band, mid_band, upper_band).
    """
    expr = as_expr(column)
    
    mid_band = sma(expr, window)
    std_dev = expr.rolling_std(window_size=window)
    
    upper_band = mid_band + (std_dev * num_std)
    lower_band = mid_band - (std_dev * num_std)
    
    return lower_band, mid_band, upper_band


def donchian_channels(high: str, low: str, window: int = 20) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """
    Donchian Channels.
    Returns (lower_channel, mid_channel, upper_channel).
    """
    upper = pl.col(high).rolling_max(window_size=window)
    lower = pl.col(low).rolling_min(window_size=window)
    mid = (upper + lower) / 2
    return lower, mid, upper


def keltner_channels(
    high: str,
    low: str,
    close: str,
    ema_span: int = 20,
    atr_window: int = 10,
    multiplier: float = 2.0,
) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """
    Keltner Channels.
    Returns (lower_channel, mid_channel, upper_channel).
    """
    from quantlab.indicators.volatility import average_true_range

    mid = ema(close, span=ema_span)
    atr = average_true_range(high, low, close, window=atr_window)
    lower = mid - (atr * multiplier)
    upper = mid + (atr * multiplier)
    return lower, mid, upper


def adx(
    high: str,
    low: str,
    close: str,
    window: int = 14,
) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """
    Average Directional Index.
    Returns (adx_line, plus_di, minus_di).
    """
    from quantlab.indicators.volatility import true_range

    high_expr = pl.col(high)
    low_expr = pl.col(low)
    up_move = high_expr - high_expr.shift(1)
    down_move = low_expr.shift(1) - low_expr

    plus_dm = pl.when((up_move > down_move) & (up_move > 0)).then(up_move).otherwise(0.0)
    minus_dm = pl.when((down_move > up_move) & (down_move > 0)).then(down_move).otherwise(0.0)
    atr = true_range(high, low, close).ewm_mean(alpha=1 / window, adjust=False)

    plus_di = 100 * plus_dm.ewm_mean(alpha=1 / window, adjust=False) / (atr + EPSILON)
    minus_di = 100 * minus_dm.ewm_mean(alpha=1 / window, adjust=False) / (atr + EPSILON)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + EPSILON)
    adx_line = dx.ewm_mean(alpha=1 / window, adjust=False)
    return adx_line, plus_di, minus_di


def aroon(high: str, low: str, window: int = 25) -> tuple[pl.Expr, pl.Expr]:
    """
    Aroon oscillator components.
    Returns (aroon_up, aroon_down).
    """

    def _periods_since_last_extreme(values: pl.Series, extreme: str) -> float | None:
        if values.has_nulls():
            return None
        target = values.max() if extreme == "max" else values.min()
        vals = values.to_list()
        idx = max(i for i, value in enumerate(vals) if value == target)
        return float(len(vals) - 1 - idx)

    periods_since_high = pl.col(high).rolling_map(
        lambda values: _periods_since_last_extreme(values, "max"),
        window_size=window,
    )
    periods_since_low = pl.col(low).rolling_map(
        lambda values: _periods_since_last_extreme(values, "min"),
        window_size=window,
    )
    aroon_up = 100 * (window - periods_since_high) / window
    aroon_down = 100 * (window - periods_since_low) / window
    return aroon_up, aroon_down


def macd_histogram(
    column: str | pl.Expr,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pl.Expr:
    """Returns the MACD histogram (MACD line - Signal line)."""
    from quantlab.indicators.momentum import macd
    macd_line, signal_line = macd(column, fast, slow, signal)
    return macd_line - signal_line
