"""Template for a custom portfolio allocation model.

Copy this file to:
    src/quantlab/portfolio_lab/models/<your_model>.py

Then register it in:
    src/quantlab/portfolio_lab/models/__init__.py
    src/quantlab/cli/portfolio_commands.py
"""

from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.portfolio_lab.models.base import AllocationModel


class CustomMomentumAllocationModel(AllocationModel):
    """Long-only example model that holds the strongest trailing-return assets."""

    def __init__(self, lookback: int = 126, top_k: int = 3) -> None:
        self.lookback = lookback
        self.top_k = top_k

    @property
    def name(self) -> str:
        return "custom_momentum"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        """Return target weights from a wide price matrix with a timestamp column."""

        cols = self._price_cols(prices)
        if not cols:
            return {}

        if len(prices) <= self.lookback:
            weight = 1.0 / len(cols)
            return {symbol: weight for symbol in cols}

        current = prices.select(cols).tail(1).to_numpy().astype(float)[0]
        past = prices.select(cols).slice(-self.lookback - 1, 1).to_numpy().astype(float)[0]
        trailing_returns = np.where(past > 0, current / past - 1.0, np.nan)

        valid = np.isfinite(trailing_returns)
        if not valid.any():
            weight = 1.0 / len(cols)
            return {symbol: weight for symbol in cols}

        ranked_idx = np.argsort(np.where(valid, trailing_returns, -np.inf))[::-1]
        selected_idx = ranked_idx[: max(1, min(self.top_k, len(cols)))]
        selected = [cols[i] for i in selected_idx if np.isfinite(trailing_returns[i])]
        if not selected:
            selected = cols

        weight = 1.0 / len(selected)
        return {symbol: (weight if symbol in selected else 0.0) for symbol in cols}
