"""
Main factors module.
Refactored for scalability. Computations are now located in `quantlab.factor_lab.core`.
"""
from __future__ import annotations

from quantlab.factor_lab.core import (
    compute_momentum_score,
    compute_volatility_score,
    compute_trend_score,
    combine_factors,
)

__all__ = [
    "compute_momentum_score",
    "compute_volatility_score",
    "compute_trend_score",
    "combine_factors",
]
