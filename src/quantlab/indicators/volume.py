"""
Volume and money-flow indicators.
All functions return Polars Expressions for maximum performance and reusability.
"""

from __future__ import annotations

import polars as pl

from quantlab.indicators._utils import EPSILON


def on_balance_volume(close: str, volume: str) -> pl.Expr:
    """On-Balance Volume (OBV)."""
    close_delta = pl.col(close).diff()
    signed_volume = (
        pl.when(close_delta > 0)
        .then(pl.col(volume))
        .when(close_delta < 0)
        .then(-pl.col(volume))
        .otherwise(0.0)
    )
    return signed_volume.cum_sum()


def accumulation_distribution_line(high: str, low: str, close: str, volume: str) -> pl.Expr:
    """Accumulation/Distribution Line (ADL)."""
    high_expr = pl.col(high)
    low_expr = pl.col(low)
    close_expr = pl.col(close)
    money_flow_multiplier = (
        (close_expr - low_expr) - (high_expr - close_expr)
    ) / (high_expr - low_expr + EPSILON)
    return (money_flow_multiplier * pl.col(volume)).cum_sum()


def chaikin_money_flow(
    high: str,
    low: str,
    close: str,
    volume: str,
    window: int = 20,
) -> pl.Expr:
    """Chaikin Money Flow (CMF)."""
    high_expr = pl.col(high)
    low_expr = pl.col(low)
    close_expr = pl.col(close)
    money_flow_multiplier = (
        (close_expr - low_expr) - (high_expr - close_expr)
    ) / (high_expr - low_expr + EPSILON)
    money_flow_volume = money_flow_multiplier * pl.col(volume)
    return money_flow_volume.rolling_sum(window_size=window) / (
        pl.col(volume).rolling_sum(window_size=window) + EPSILON
    )


def money_flow_index(
    high: str,
    low: str,
    close: str,
    volume: str,
    window: int = 14,
) -> pl.Expr:
    """Money Flow Index (MFI)."""
    typical_price = (pl.col(high) + pl.col(low) + pl.col(close)) / 3
    raw_money_flow = typical_price * pl.col(volume)
    delta = typical_price.diff()
    positive_flow = pl.when(delta > 0).then(raw_money_flow).otherwise(0.0)
    negative_flow = pl.when(delta < 0).then(raw_money_flow).otherwise(0.0)
    money_flow_ratio = positive_flow.rolling_sum(window_size=window) / (
        negative_flow.rolling_sum(window_size=window) + EPSILON
    )
    return 100 - (100 / (1 + money_flow_ratio))


def rolling_vwap(close: str, volume: str, window: int = 20) -> pl.Expr:
    """Rolling volume-weighted average price."""
    price_volume = pl.col(close) * pl.col(volume)
    return price_volume.rolling_sum(window_size=window) / (
        pl.col(volume).rolling_sum(window_size=window) + EPSILON
    )
