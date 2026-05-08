from __future__ import annotations

import logging

import numpy as np
import polars as pl

from quantlab.portfolio_lab.covariance import clean_returns, estimate_covariance
from quantlab.portfolio_lab.models.base import AllocationModel

logger = logging.getLogger(__name__)

class MinVarianceModel(AllocationModel):
    """
    Minimum variance portfolio using CVXPY.
    Long-only, fully invested, with optional per-asset weight bounds.
    """

    def __init__(
        self,
        lookback: int = 120,
        max_weight: float = 0.5,
        min_weight: float = 0.0,
        covariance_method: str = "shrinkage",
        shrinkage: float = 0.10,
        ewma_lambda: float = 0.94,
        l2_reg: float = 1e-6,
    ) -> None:
        self.lookback = lookback
        self.max_weight = max_weight
        self.min_weight = min_weight
        self.covariance_method = covariance_method
        self.shrinkage = shrinkage
        self.ewma_lambda = ewma_lambda
        self.l2_reg = l2_reg

    @property
    def name(self) -> str:
        return "min_variance"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        import cvxpy as cp

        returns, cols = self._returns(prices)
        n = len(cols)
        if n == 0:
            return {}
        if n == 1:
            return {cols[0]: 1.0}

        def equal_weight() -> dict[str, float]:
            return dict.fromkeys(cols, 1.0 / n)

        r = returns[-self.lookback:] if len(returns) >= self.lookback else returns
        if len(r) < 2:
            return equal_weight()

        r = clean_returns(r)
        if len(r) < 2:
            return equal_weight()

        sigma = estimate_covariance(
            r,
            method=self.covariance_method,
            shrinkage=self.shrinkage,
            ewma_lambda=self.ewma_lambda,
        )

        w = cp.Variable(n)
        objective = cp.Minimize(
            cp.quad_form(w, cp.psd_wrap(sigma)) + self.l2_reg * cp.sum_squares(w)
        )
        constraints = [
            cp.sum(w) == 1,
            w >= self.min_weight,
            w <= self.max_weight,
        ]
        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.CLARABEL, verbose=False)
            if w.value is None:
                raise ValueError("Solver returned None")
            weights = np.clip(w.value, 0, None)
            total = weights.sum()
            if not np.isfinite(total) or total <= 0:
                raise ValueError("Solver returned invalid weights")
            weights /= total
        except Exception as e:
            logger.warning(f"[MinVariance] Solver failed ({e}), falling back to equal weight")
            weights = np.ones(n) / n

        return dict(zip(cols, weights.tolist()))
