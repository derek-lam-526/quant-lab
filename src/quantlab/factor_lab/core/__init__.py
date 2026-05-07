"""
Factor package initialization.
"""
from __future__ import annotations

from quantlab.factor_lab.core.composite import combine_factors
from quantlab.factor_lab.core.momentum import compute_momentum_score
from quantlab.factor_lab.core.trend import compute_trend_score
from quantlab.factor_lab.core.volatility import compute_volatility_score

__all__ = [
    "compute_momentum_score",
    "compute_volatility_score",
    "compute_trend_score",
    "combine_factors",
]
