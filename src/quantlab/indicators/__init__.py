"""
QuantLab Indicator Library.

A sophisticated library of technical and quantitative indicators built purely
using Polars Expressions. Because they return expressions, they can be evaluated
lazily and highly efficiently in parallel across thousands of assets.
"""

from __future__ import annotations

from quantlab.indicators.momentum import (
    commodity_channel_index,
    macd,
    momentum,
    rate_of_change,
    rsi,
    stochastic_oscillator,
    true_strength_index,
    williams_r,
)
from quantlab.indicators.trend import (
    adx,
    aroon,
    bollinger_bands,
    donchian_channels,
    ema,
    keltner_channels,
    macd_histogram,
    sma,
    wma,
)
from quantlab.indicators.volatility import (
    average_true_range,
    downside_deviation,
    normalized_average_true_range,
    rolling_volatility,
    true_range,
    ulcer_index,
)
from quantlab.indicators.volume import (
    accumulation_distribution_line,
    chaikin_money_flow,
    money_flow_index,
    on_balance_volume,
    rolling_vwap,
)

__all__ = [
    # Momentum
    "rsi",
    "macd",
    "rate_of_change",
    "momentum",
    "stochastic_oscillator",
    "williams_r",
    "commodity_channel_index",
    "true_strength_index",
    
    # Trend
    "sma",
    "ema",
    "wma",
    "bollinger_bands",
    "donchian_channels",
    "keltner_channels",
    "adx",
    "aroon",
    "macd_histogram",
    
    # Volatility
    "rolling_volatility",
    "true_range",
    "average_true_range",
    "normalized_average_true_range",
    "downside_deviation",
    "ulcer_index",

    # Volume
    "on_balance_volume",
    "accumulation_distribution_line",
    "chaikin_money_flow",
    "money_flow_index",
    "rolling_vwap",
]
