from __future__ import annotations
from typing import Optional
import numpy as np
import polars as pl
from quantlab.portfolio_lab.models.base import AllocationModel

class MomentumModel(AllocationModel):
    """
    Rank assets by momentum (past N-day return) and allocate
    proportionally among the top K assets. Bottom-ranked assets get 0.
    """

    def __init__(
        self,
        lookback: int = 252,
        top_k: Optional[int] = None,
        equal_weight_winners: bool = True,
    ) -> None:
        self.lookback = lookback
        self.top_k = top_k
        self.equal_weight_winners = equal_weight_winners

    @property
    def name(self) -> str:
        return "momentum"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        cols = self._price_cols(prices)
        arr = prices.select(cols).to_numpy().astype(float)

        if len(arr) < self.lookback + 1:
            n = len(cols)
            return {c: 1.0 / n for c in cols}

        recent = arr[-1]
        past = arr[-self.lookback - 1]
        momentum = (recent - past) / past

        k = self.top_k or len(cols)
        ranked = np.argsort(momentum)[::-1]  # descending
        winners = ranked[:k]
        # Only include assets with positive momentum
        winners = [i for i in winners if momentum[i] > 0]

        if not winners:
            n = len(cols)
            return {c: 1.0 / n for c in cols}

        weights = np.zeros(len(cols))
        if self.equal_weight_winners:
            weights[winners] = 1.0 / len(winners)
        else:
            m = momentum[winners]
            weights[winners] = m / m.sum()

        return dict(zip(cols, weights.tolist()))
