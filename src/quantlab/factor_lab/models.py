"""
Allocation models that use factor scores for portfolio construction.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import polars as pl

from quantlab.portfolio_lab.allocations import AllocationModel
from quantlab.factor_lab.factors import (
    compute_momentum_score,
    compute_volatility_score,
    compute_trend_score,
    combine_factors,
)

logger = logging.getLogger(__name__)


class MultiFactorModel(AllocationModel):
    """
    Constructs a portfolio by scoring assets across multiple factors and
    allocating to the top quartile/decile (long-only).
    """

    def __init__(
        self,
        factors: dict[str, float],
        top_k: int = 5,
        lookback: int = 252,
    ) -> None:
        """
        factors: dict mapping factor name to its weight.
                 Supported: 'momentum', 'low_vol', 'trend'
        top_k: Number of top-scoring assets to hold.
        lookback: Base lookback period.
        """
        self.factors = factors
        self.top_k = top_k
        self.lookback = lookback

    @property
    def name(self) -> str:
        f_str = "_".join(self.factors.keys())
        return f"multifactor_{f_str}"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        cols = self._price_cols(prices)
        if len(prices) < self.lookback:
            # Fall back to equal weight if not enough data
            return {c: 1.0 / len(cols) for c in cols}

        dfs = []
        weights = []

        for factor_name, weight in self.factors.items():
            if factor_name == "momentum":
                dfs.append(compute_momentum_score(prices, lookback=self.lookback))
            elif factor_name == "low_vol":
                # Typical low vol lookback is shorter, e.g., 60 days
                dfs.append(compute_volatility_score(prices, lookback=min(60, self.lookback), invert=True))
            elif factor_name == "trend":
                dfs.append(compute_trend_score(prices, fast=50, slow=self.lookback))
            else:
                logger.warning(f"[MultiFactor] Unknown factor: {factor_name}")
                continue
            weights.append(weight)

        if not dfs:
            return {c: 1.0 / len(cols) for c in cols}

        composite_df = combine_factors(dfs, weights)
        
        # Get the latest scores
        latest_scores = composite_df.select(cols).row(-1)
        
        # Identify the top K assets
        score_dict = {cols[i]: latest_scores[i] for i in range(len(cols))}
        
        # Filter out NaNs
        valid_scores = {k: v for k, v in score_dict.items() if not np.isnan(v)}
        
        if not valid_scores:
            return {c: 1.0 / len(cols) for c in cols}
            
        # Sort descending
        sorted_assets = sorted(valid_scores.items(), key=lambda x: x[1], reverse=True)
        top_assets = [a[0] for a in sorted_assets[:self.top_k]]
        
        # Equal weight the top K
        target_weight = 1.0 / len(top_assets)
        return {c: target_weight if c in top_assets else 0.0 for c in cols}
