from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any
import polars as pl

class TradingStrategy(ABC):
    """
    Base class for active trading strategies.
    Generates target position signals (-1.0 to 1.0) for each asset.
    """

    @abstractmethod
    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        """
        prices: Wide-format dataframe containing 'timestamp' and asset columns.
        Returns: 
            signals: Wide-format dataframe with the same columns, where values
                 represent target portfolio allocation (-1.0 for 100% short, 
                 1.0 for 100% long, 0.0 for cash).
            indicators: Dictionary mapping asset symbol to a DataFrame of indicators 
                 (must contain 'timestamp' column) to be plotted on the dashboard.
        """
        ...
        
    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    def description(self) -> str:
        """Human-readable strategy description for reports."""
        doc = self.__class__.__doc__ or ""
        return " ".join(line.strip() for line in doc.strip().splitlines() if line.strip())

    @property
    def rules(self) -> list[str]:
        """Ordered strategy rules for reports."""
        return []

    @property
    def parameters(self) -> dict[str, Any]:
        """Strategy parameters for reproducibility and report display."""
        return {}
