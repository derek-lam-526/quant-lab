from __future__ import annotations

import logging

import numpy as np
import polars as pl

from quantlab.portfolio_lab.covariance import clean_returns, estimate_covariance
from quantlab.portfolio_lab.models.base import AllocationModel

logger = logging.getLogger(__name__)

class RiskParityModel(AllocationModel):
    """
    Equal Risk Contribution (ERC) portfolio.
    Each asset contributes equally to total portfolio risk.
    Solved via scipy optimisation.
    """

    def __init__(
        self,
        lookback: int = 120,
        covariance_method: str = "shrinkage",
        shrinkage: float = 0.10,
        ewma_lambda: float = 0.94,
    ) -> None:
        self.lookback = lookback
        self.covariance_method = covariance_method
        self.shrinkage = shrinkage
        self.ewma_lambda = ewma_lambda

    @property
    def name(self) -> str:
        return "risk_parity"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        from scipy.optimize import minimize

        returns, cols = self._returns(prices)
        r = returns[-self.lookback:] if len(returns) >= self.lookback else returns
        n = len(cols)
        if n == 0:
            return {}
        if n == 1:
            return {cols[0]: 1.0}
        r = clean_returns(r)
        if len(r) < 2:
            return dict.fromkeys(cols, 1.0 / n)
        sigma = estimate_covariance(
            r,
            method=self.covariance_method,
            shrinkage=self.shrinkage,
            ewma_lambda=self.ewma_lambda,
        )

        def _portfolio_vol(w: np.ndarray) -> float:
            return float(np.sqrt(w @ sigma @ w))

        def _risk_contributions(w: np.ndarray) -> np.ndarray:
            pv = _portfolio_vol(w)
            if pv <= 1e-12:
                return np.zeros_like(w)
            mrc = sigma @ w / pv  # marginal risk contributions
            return w * mrc        # total risk contributions

        def _erc_objective(w: np.ndarray) -> float:
            rc = _risk_contributions(w)
            target = np.ones(n) / n  # equal risk
            if np.sum(rc) <= 1e-12:
                return 1.0
            return float(np.sum((rc / rc.sum() - target) ** 2))

        w0 = np.ones(n) / n
        bounds = [(0.01, 1.0)] * n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

        result = minimize(
            _erc_objective, w0, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9},
        )

        if result.success:
            weights = np.clip(result.x, 0, None)
            weights /= weights.sum()
        else:
            logger.warning(f"[RiskParity] Optimisation did not converge: {result.message}")
            weights = np.ones(n) / n

        return dict(zip(cols, weights.tolist()))
