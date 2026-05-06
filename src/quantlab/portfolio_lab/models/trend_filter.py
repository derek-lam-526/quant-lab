from __future__ import annotations
import numpy as np
import polars as pl
from quantlab.portfolio_lab.models.base import AllocationModel

class TrendFilterModel(AllocationModel):
    """
    Wraps another model. If an asset is below its N-day SMA, its weight is
    set to 0. The freed weight is either moved to cash or redistributed.
    """

    def __init__(
        self,
        core_model: AllocationModel,
        lookback: int = 200,
        move_to_cash: bool = True,
    ) -> None:
        self.core_model = core_model
        self.lookback = lookback
        self.move_to_cash = move_to_cash

    @property
    def name(self) -> str:
        return f"{self.core_model.name}_trend"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        base_weights = self.core_model.fit(prices)
        cols = self._price_cols(prices)
        arr = prices.select(cols).to_numpy().astype(float)

        if len(arr) < self.lookback:
            return base_weights

        current = arr[-1]
        sma = np.mean(arr[-self.lookback:], axis=0)

        final_weights = {}
        for i, c in enumerate(cols):
            w = base_weights.get(c, 0.0)
            if current[i] < sma[i]:
                final_weights[c] = 0.0
            else:
                final_weights[c] = w

        total = sum(final_weights.values())
        if not self.move_to_cash and total > 0:
            return {k: v / total for k, v in final_weights.items()}
        
        return final_weights
