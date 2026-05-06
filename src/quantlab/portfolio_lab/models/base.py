from __future__ import annotations

import logging
from abc import ABC, abstractmethod
import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

class AllocationModel(ABC):
    """Base class for all allocation models."""

    @abstractmethod
    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        """
        Compute target weights from a wide-format price matrix.
        prices: columns = symbols, rows = dates (timestamp column included)
        Returns: {symbol: weight} summing to ~1.0
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    @staticmethod
    def _price_cols(prices: pl.DataFrame) -> list[str]:
        return [c for c in prices.columns if c != "timestamp"]

    @staticmethod
    def _returns(prices: pl.DataFrame) -> np.ndarray:
        """Return a (T, N) numpy array of simple returns."""
        cols = [c for c in prices.columns if c != "timestamp"]
        arr = prices.select(cols).to_numpy().astype(float)
        returns = np.diff(arr, axis=0) / arr[:-1]
        return returns, cols
