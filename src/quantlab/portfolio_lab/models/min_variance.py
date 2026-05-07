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

        r = r[np.all(np.isfinite(r), axis=1)]
        if len(r) < 2:
            return equal_weight()

        Sigma = np.atleast_2d(np.cov(r, rowvar=False)).astype(float)
        Sigma = np.nan_to_num(Sigma, nan=0.0, posinf=0.0, neginf=0.0)
        Sigma = (Sigma + Sigma.T) / 2.0
        if Sigma.shape != (n, n):
            return equal_weight()
        try:
            min_eig = float(np.min(np.linalg.eigvalsh(Sigma)))
        except np.linalg.LinAlgError:
            return equal_weight()
        if not np.isfinite(min_eig):
            return equal_weight()
        if min_eig < 1e-10:
            Sigma = Sigma + np.eye(n) * (1e-10 - min_eig)

        w = cp.Variable(n)
        objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma)))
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
