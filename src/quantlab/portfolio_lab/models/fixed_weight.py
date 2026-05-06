from __future__ import annotations
import logging
import polars as pl
from quantlab.portfolio_lab.models.base import AllocationModel

logger = logging.getLogger(__name__)

class FixedWeightModel(AllocationModel):
    """User-specified fixed weights. No fitting needed."""

    def __init__(self, weights: dict[str, float]) -> None:
        total = sum(weights.values())
        self._weights = {k: v / total for k, v in weights.items()}  # normalise

    @property
    def name(self) -> str:
        return "fixed_weight"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        # Validate all symbols present
        cols = self._price_cols(prices)
        missing = [s for s in self._weights if s not in cols]
        if missing:
            logger.warning(f"[FixedWeight] Symbols not in price data: {missing}")
        return {k: v for k, v in self._weights.items() if k in cols}
