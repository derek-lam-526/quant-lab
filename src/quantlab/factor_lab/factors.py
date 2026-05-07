"""
Main factors module.
Refactored for scalability. Computations are now located in `quantlab.factor_lab.core`.
"""
from __future__ import annotations

from quantlab.factor_lab.core import (
    combine_factors,
    compute_momentum_score,
    compute_trend_score,
    compute_volatility_score,
)
from quantlab.factor_lab.library import (
    combine_factor_panels,
    compute_factor_panel,
    compute_factor_panels,
    default_factor_specs,
)
from quantlab.factor_lab.research import (
    compute_forward_returns,
    evaluate_factor,
    run_factor_research,
)
from quantlab.factor_lab.schemas import FactorPanel, FactorSpec, ForwardReturnPanel

__all__ = [
    "FactorPanel",
    "FactorSpec",
    "ForwardReturnPanel",
    "combine_factor_panels",
    "compute_momentum_score",
    "compute_volatility_score",
    "compute_trend_score",
    "combine_factors",
    "compute_factor_panel",
    "compute_factor_panels",
    "compute_forward_returns",
    "default_factor_specs",
    "evaluate_factor",
    "run_factor_research",
]
