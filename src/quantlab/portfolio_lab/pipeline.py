"""
Pipeline for model-driven portfolio construction.
Connects data -> features -> regime -> model -> constraints -> weights.
"""

from __future__ import annotations

import logging
from typing import Optional

import polars as pl
import numpy as np

from quantlab.portfolio_lab.allocations import AllocationModel
from quantlab.portfolio_lab.regime import RegimeDetector

logger = logging.getLogger(__name__)


class RegimeAwareModel(AllocationModel):
    """
    An allocation model that switches between sub-models based on the current market regime.
    """

    def __init__(
        self,
        regime_models: dict[str, AllocationModel],
        regime_detector: RegimeDetector,
        default_model: str,
    ) -> None:
        """
        regime_models: Dict mapping regime names to AllocationModel instances.
        regime_detector: A RegimeDetector to evaluate current state.
        default_model: Key to use if regime_detector returns an unknown regime.
        """
        self.regime_models = regime_models
        self.regime_detector = regime_detector
        self.default_model = default_model

    @property
    def name(self) -> str:
        return "regime_aware"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        regime = self.regime_detector.get_regime(prices)
        
        if regime in self.regime_models:
            active_model = self.regime_models[regime]
        else:
            logger.debug(f"[RegimeAwareModel] Unknown regime '{regime}', falling back to '{self.default_model}'")
            active_model = self.regime_models[self.default_model]
            
        logger.debug(f"[RegimeAwareModel] Detected regime: '{regime}', using model: {active_model.name}")
        return active_model.fit(prices)


class ConstraintFilter:
    """Applies constraints (e.g. max weight) to an allocation."""
    
    def __init__(self, max_weight: float = 1.0, min_weight: float = 0.0):
        self.max_weight = max_weight
        self.min_weight = min_weight
        
    def apply(self, weights: dict[str, float]) -> dict[str, float]:
        """Project weights into deterministic long-only bounds that sum to 1."""
        if not weights:
            return weights

        keys = list(weights.keys())
        n_assets = len(keys)
        lower = np.full(n_assets, self.min_weight, dtype=float)
        upper = np.full(n_assets, self.max_weight, dtype=float)

        if float(np.sum(lower)) > 1.0 + 1e-12:
            raise ValueError("Minimum weights are infeasible: sum(min_weight) > 1")
        if float(np.sum(upper)) < 1.0 - 1e-12:
            raise ValueError("Maximum weights are infeasible: sum(max_weight) < 1")

        raw = np.array([max(float(weights[k]), 0.0) for k in keys], dtype=float)
        if raw.sum() <= 0:
            raw = np.ones(n_assets, dtype=float) / n_assets
        else:
            raw = raw / raw.sum()

        projected = np.clip(raw, lower, upper)
        for _ in range(n_assets * 2 + 2):
            diff = 1.0 - float(projected.sum())
            if abs(diff) < 1e-12:
                break
            if diff > 0:
                room = upper - projected
                eligible = room > 1e-12
                if not np.any(eligible):
                    break
                allocation = room / room[eligible].sum()
                projected += np.where(eligible, min(diff, room[eligible].sum()) * allocation, 0.0)
                projected = np.minimum(projected, upper)
            else:
                room = projected - lower
                eligible = room > 1e-12
                if not np.any(eligible):
                    break
                reduction = room / room[eligible].sum()
                projected -= np.where(eligible, min(-diff, room[eligible].sum()) * reduction, 0.0)
                projected = np.maximum(projected, lower)

        projected = projected / projected.sum()
        return {k: float(v) for k, v in zip(keys, projected)}


class PipelineModel(AllocationModel):
    """
    Wraps an AllocationModel with pre-processing (features) and post-processing (constraints).
    """

    def __init__(
        self,
        core_model: AllocationModel,
        constraint: Optional[ConstraintFilter] = None,
    ) -> None:
        self.core_model = core_model
        self.constraint = constraint

    @property
    def name(self) -> str:
        return f"pipeline_{self.core_model.name}"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        weights = self.core_model.fit(prices)
        
        if self.constraint:
            weights = self.constraint.apply(weights)
            
        return weights
