from __future__ import annotations
import polars as pl
from quantlab.portfolio_lab.models.base import AllocationModel

class EqualWeightModel(AllocationModel):
    """Equally weight all symbols in the universe."""

    @property
    def name(self) -> str:
        return "equal_weight"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        cols = self._price_cols(prices)
        w = 1.0 / len(cols)
        return {c: w for c in cols}
