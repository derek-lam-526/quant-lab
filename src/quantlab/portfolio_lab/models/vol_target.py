from __future__ import annotations
import numpy as np
import polars as pl
from quantlab.portfolio_lab.models.base import AllocationModel

class VolatilityTargetModel(AllocationModel):
    """
    Wraps another model. Scales total exposure up or down to hit a target
    portfolio volatility. Excess weight is cash, >1.0 means leverage.
    """

    def __init__(
        self,
        core_model: AllocationModel,
        target_vol_annual: float = 0.10,
        lookback: int = 20,
        max_leverage: float = 1.5,
    ) -> None:
        self.core_model = core_model
        self.target_vol = target_vol_annual
        self.lookback = lookback
        self.max_leverage = max_leverage

    @property
    def name(self) -> str:
        return f"{self.core_model.name}_voltarget"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        base_weights = self.core_model.fit(prices)
        returns, cols = self._returns(prices)
        
        r = returns[-self.lookback:] if len(returns) >= self.lookback else returns
        if len(r) < 2:
            return base_weights

        # Compute realized portfolio volatility
        w_arr = np.array([base_weights.get(c, 0.0) for c in cols])
        port_returns = r @ w_arr
        realized_vol = np.std(port_returns, ddof=1) * np.sqrt(252)

        if realized_vol <= 1e-8:
            return base_weights

        scalar = self.target_vol / realized_vol
        scalar = min(scalar, self.max_leverage)

        return {k: v * scalar for k, v in base_weights.items()}
