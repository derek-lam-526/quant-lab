from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.portfolio_lab.covariance import robust_volatility
from quantlab.portfolio_lab.models.base import AllocationModel


class InverseVolatilityModel(AllocationModel):
    """
    Allocate inversely proportional to each asset's realised volatility.
    Assets with lower vol get higher weights.
    """

    def __init__(self, lookback: int = 60, volatility_estimator: str = "standard") -> None:
        self.lookback = lookback
        self.volatility_estimator = volatility_estimator

    @property
    def name(self) -> str:
        return "inverse_volatility"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        returns, cols = self._returns(prices)
        # Use last `lookback` periods
        r = returns[-self.lookback:] if len(returns) >= self.lookback else returns
        if len(r) < 2:
            # Not enough history — fall back to equal weight
            n = len(cols)
            return {c: 1.0 / n for c in cols}
        if self.volatility_estimator == "robust":
            vols = robust_volatility(r)
        else:
            vols = np.std(r, axis=0, ddof=1)
        vols = np.where((vols == 0) | np.isnan(vols), 1e-8, vols)
        inv_vol = 1.0 / vols
        weights = inv_vol / inv_vol.sum()
        return dict(zip(cols, weights.tolist()))
