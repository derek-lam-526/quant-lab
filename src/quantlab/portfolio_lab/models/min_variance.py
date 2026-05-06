from __future__ import annotations
import logging
import numpy as np
import polars as pl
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
    ) -> None:
        self.lookback = lookback
        self.max_weight = max_weight
        self.min_weight = min_weight

    @property
    def name(self) -> str:
        return "min_variance"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        import cvxpy as cp

        returns, cols = self._returns(prices)
        r = returns[-self.lookback:] if len(returns) >= self.lookback else returns
        n = len(cols)

        Sigma = np.cov(r.T)
        w = cp.Variable(n)
        objective = cp.Minimize(cp.quad_form(w, Sigma))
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
            weights /= weights.sum()
        except Exception as e:
            logger.warning(f"[MinVariance] Solver failed ({e}), falling back to equal weight")
            weights = np.ones(n) / n

        return dict(zip(cols, weights.tolist()))
