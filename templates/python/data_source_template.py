"""Template for a custom market data source.

Copy this file to:
    src/quantlab/qdata/sources/<your_source>.py

Then register the source in:
    src/quantlab/qdata/schemas.py
    src/quantlab/cli/data_commands.py
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

import polars as pl

from quantlab.qdata.schemas import Timeframe
from quantlab.qdata.sources.base import BaseDataSource


class CustomDataSource(BaseDataSource):
    """Example data-source skeleton that returns canonical QuantLab bars."""

    @property
    def source_name(self) -> str:
        return "custom"

    def fetch_daily_bars(
        self,
        symbols: list[str],
        start: date | str,
        end: Optional[date | str] = None,
    ) -> pl.DataFrame:
        """Fetch daily bars and return the canonical QuantLab schema."""

        raise NotImplementedError("Connect your daily data API here")

    def fetch_intraday_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe,
        start: datetime | str,
        end: Optional[datetime | str] = None,
    ) -> pl.DataFrame:
        """Fetch intraday bars and return the canonical QuantLab schema."""

        raise NotImplementedError("Connect your intraday data API here")

    def fetch_metadata(self, symbols: list[str]) -> pl.DataFrame:
        """Return static metadata for symbols."""

        return pl.DataFrame(
            {
                "symbol": symbols,
                "name": [""] * len(symbols),
                "exchange": [""] * len(symbols),
                "currency": ["USD"] * len(symbols),
                "sector": [None] * len(symbols),
                "industry": [None] * len(symbols),
                "is_etf": [False] * len(symbols),
                "description": [""] * len(symbols),
            }
        )

    @classmethod
    def empty_bars(cls) -> pl.DataFrame:
        """Convenience empty frame with canonical columns."""

        return pl.DataFrame(schema={column: pl.Null for column in cls._canonical_columns()})
