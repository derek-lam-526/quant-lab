from __future__ import annotations
import logging
import numpy as np
import polars as pl
from quantlab.portfolio_lab.models.base import AllocationModel

logger = logging.getLogger(__name__)

class RiskParityModel(AllocationModel):
    """
    Equal Risk Contribution (ERC) portfolio.
    Each asset contributes equally to total portfolio risk.
    Solved via scipy optimisation.
    """

    def __init__(self, lookback: int = 120) -> None:
        self.lookback = lookback

    @property
    def name(self) -> str:
        return "risk_parity"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        from scipy.optimize import minimize

        returns, cols = self._returns(prices)
        r = returns[-self.lookback:] if len(returns) >= self.lookback else returns
        n = len(cols)
        Sigma = np.cov(r.T)

        def _portfolio_vol(w: np.ndarray) -> float:
            return float(np.sqrt(w @ Sigma @ w))

        def _risk_contributions(w: np.ndarray) -> np.ndarray:
            pv = _portfolio_vol(w)
            mrc = Sigma @ w / pv  # marginal risk contributions
            return w * mrc        # total risk contributions

        def _erc_objective(w: np.ndarray) -> float:
            rc = _risk_contributions(w)
            target = np.ones(n) / n  # equal risk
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
