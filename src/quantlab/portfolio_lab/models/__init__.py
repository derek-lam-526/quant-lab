"""
Package for modular allocation models.
"""
from __future__ import annotations

from quantlab.portfolio_lab.models.base import AllocationModel
from quantlab.portfolio_lab.models.equal_weight import EqualWeightModel
from quantlab.portfolio_lab.models.fixed_weight import FixedWeightModel
from quantlab.portfolio_lab.models.inverse_vol import InverseVolatilityModel
from quantlab.portfolio_lab.models.min_variance import MinVarianceModel
from quantlab.portfolio_lab.models.risk_parity import RiskParityModel
from quantlab.portfolio_lab.models.momentum import MomentumModel
from quantlab.portfolio_lab.models.trend_filter import TrendFilterModel
from quantlab.portfolio_lab.models.vol_target import VolatilityTargetModel

__all__ = [
    "AllocationModel",
    "EqualWeightModel",
    "FixedWeightModel",
    "InverseVolatilityModel",
    "MinVarianceModel",
    "RiskParityModel",
    "MomentumModel",
    "TrendFilterModel",
    "VolatilityTargetModel",
]
