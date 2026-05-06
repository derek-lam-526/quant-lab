"""
QuantLab Indicator Library.

A sophisticated library of technical and quantitative indicators built purely
using Polars Expressions. Because they return expressions, they can be evaluated
lazily and highly efficiently in parallel across thousands of assets.
"""

from __future__ import annotations

from quantlab.indicators.momentum import rsi, macd, rate_of_change, stochastic_oscillator
from quantlab.indicators.trend import sma, ema, bollinger_bands, macd_histogram
from quantlab.indicators.volatility import rolling_volatility, average_true_range

__all__ = [
    # Momentum
    "rsi",
    "macd",
    "rate_of_change",
    "stochastic_oscillator",
    
    # Trend
    "sma",
    "ema",
    "bollinger_bands",
    "macd_histogram",
    
    # Volatility
    "rolling_volatility",
    "average_true_range",
]
