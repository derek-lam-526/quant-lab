"""
Main allocations module.
This file has been refactored for scalability. All models now live in the `models/` directory.
"""
from __future__ import annotations

from quantlab.portfolio_lab.models import (
    AllocationModel,
    EqualWeightModel,
    FixedWeightModel,
    InverseVolatilityModel,
    MinVarianceModel,
    RiskParityModel,
    MomentumModel,
    TrendFilterModel,
    VolatilityTargetModel,
)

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
