"""Abstract base class for all data sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional

import polars as pl

from quantlab.qdata.schemas import Timeframe


class BaseDataSource(ABC):
    """All data sources must implement this interface."""

    @abstractmethod
    def fetch_daily_bars(
        self,
        symbols: list[str],
        start: date | str,
        end: Optional[date | str] = None,
    ) -> pl.DataFrame:
        """
        Fetch daily OHLCV bars for a list of symbols.
        Returns a Polars DataFrame conforming to the canonical bar schema.
        """
        ...

    @abstractmethod
    def fetch_intraday_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe,
        start: datetime | str,
        end: Optional[datetime | str] = None,
    ) -> pl.DataFrame:
        """
        Fetch intraday OHLCV bars.
        Returns a Polars DataFrame conforming to the canonical bar schema.
        """
        ...

    @abstractmethod
    def fetch_metadata(self, symbols: list[str]) -> pl.DataFrame:
        """Fetch static asset metadata (name, exchange, asset class, etc.)."""
        ...

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable source name, e.g. 'yahoo' or 'alpaca'."""
        ...

    # ── Shared helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _canonical_columns() -> list[str]:
        """The expected column order for any bar DataFrame."""
        return [
            "symbol",
            "timestamp",
            "timeframe",
            "source",
            "feed",
            "open",
            "high",
            "low",
            "close",
            "adjusted_close",
            "volume",
            "vwap",
            "trade_count",
            "currency",
            "timezone",
        ]
