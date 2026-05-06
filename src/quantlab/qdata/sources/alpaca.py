"""Alpaca Markets data source — intraday + daily bars via alpaca-py."""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Optional

import polars as pl
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame as AlpacaTimeFrame
from alpaca.data.timeframe import TimeFrameUnit

from quantlab.qdata.schemas import DataFeed, DataSource, Timeframe
from quantlab.qdata.sources.base import BaseDataSource
from quantlab.settings import settings

logger = logging.getLogger(__name__)

# Map our Timeframe enum → Alpaca TimeFrame
_TF_MAP: dict[Timeframe, AlpacaTimeFrame] = {
    Timeframe.MIN_1: AlpacaTimeFrame(1, TimeFrameUnit.Minute),
    Timeframe.MIN_5: AlpacaTimeFrame(5, TimeFrameUnit.Minute),
    Timeframe.MIN_15: AlpacaTimeFrame(15, TimeFrameUnit.Minute),
    Timeframe.MIN_30: AlpacaTimeFrame(30, TimeFrameUnit.Minute),
    Timeframe.HOUR_1: AlpacaTimeFrame(1, TimeFrameUnit.Hour),
    Timeframe.HOUR_4: AlpacaTimeFrame(4, TimeFrameUnit.Hour),
    Timeframe.DAY_1: AlpacaTimeFrame(1, TimeFrameUnit.Day),
}


class AlpacaDataSource(BaseDataSource):
    """Fetches bars from Alpaca Markets via alpaca-py SDK."""

    def __init__(self) -> None:
        if not settings.alpaca_api_key or not settings.alpaca_secret_key:
            raise ValueError(
                "Alpaca API credentials not found. "
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY in your .env file."
            )
        self._client = StockHistoricalDataClient(
            api_key=settings.alpaca_api_key,
            secret_key=settings.alpaca_secret_key,
        )
        self._feed = settings.alpaca_feed  # "iex" or "sip"
        logger.info(f"[Alpaca] Initialised with feed={self._feed}")

    @property
    def source_name(self) -> str:
        return "alpaca"

    def fetch_daily_bars(
        self,
        symbols: list[str],
        start: date | str,
        end: Optional[date | str] = None,
    ) -> pl.DataFrame:
        """Fetch daily bars from Alpaca (useful to cross-check vs Yahoo)."""
        return self._fetch_bars(symbols, Timeframe.DAY_1, start, end)

    def fetch_intraday_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe,
        start: datetime | str,
        end: Optional[datetime | str] = None,
    ) -> pl.DataFrame:
        """Fetch intraday bars from Alpaca IEX or SIP feed."""
        return self._fetch_bars(symbols, timeframe, start, end)

    def _fetch_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe,
        start: date | datetime | str,
        end: Optional[date | datetime | str],
    ) -> pl.DataFrame:
        alpaca_tf = _TF_MAP.get(timeframe)
        if alpaca_tf is None:
            raise ValueError(f"Alpaca does not support timeframe: {timeframe}")

        # Normalise to datetime with UTC
        start_dt = _to_utc_datetime(start)
        end_dt = _to_utc_datetime(end) if end else None

        logger.info(
            f"[Alpaca] Fetching {timeframe.value} bars: {symbols} | "
            f"{start_dt.date()} → {end_dt.date() if end_dt else 'now'} | feed={self._feed}"
        )

        request = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=alpaca_tf,
            start=start_dt,
            end=end_dt,
            feed=self._feed,
        )

        try:
            bars = self._client.get_stock_bars(request)
        except Exception as e:
            logger.error(f"[Alpaca] Request failed: {e}")
            raise

        df_pandas = bars.df
        if df_pandas is None or df_pandas.empty:
            logger.warning(f"[Alpaca] No data returned for {symbols}")
            return pl.DataFrame(schema=self._bar_schema())

        # alpaca-py returns MultiIndex (symbol, timestamp) — reset
        df_pandas = df_pandas.reset_index()
        df_pandas.columns = [c.lower() for c in df_pandas.columns]

        feed_value = DataFeed.SIP.value if self._feed == "sip" else DataFeed.IEX.value

        pl_df = pl.from_pandas(df_pandas).rename(
            {"vwap": "vwap", "trade_count": "trade_count"}
        ).with_columns(
            [
                pl.lit(timeframe.value).alias("timeframe"),
                pl.lit(DataSource.ALPACA.value).alias("source"),
                pl.lit(feed_value).alias("feed"),
                pl.lit(None).cast(pl.Float64).alias("adjusted_close"),
                pl.lit("USD").alias("currency"),
                pl.lit("America/New_York").alias("timezone"),
            ]
        ).select(self._canonical_columns())

        logger.info(f"[Alpaca] Fetched {len(pl_df):,} bars for {len(symbols)} symbol(s)")
        return pl_df.sort(["symbol", "timestamp"])

    def fetch_metadata(self, symbols: list[str]) -> pl.DataFrame:
        """Alpaca doesn't provide rich metadata — return minimal stubs."""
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

    @staticmethod
    def _bar_schema() -> dict:
        return {
            "symbol": pl.Utf8,
            "timestamp": pl.Datetime("us", "UTC"),
            "timeframe": pl.Utf8,
            "source": pl.Utf8,
            "feed": pl.Utf8,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "adjusted_close": pl.Float64,
            "volume": pl.Int64,
            "vwap": pl.Float64,
            "trade_count": pl.Int64,
            "currency": pl.Utf8,
            "timezone": pl.Utf8,
        }


def _to_utc_datetime(dt: date | datetime | str) -> datetime:
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if isinstance(dt, date) and not isinstance(dt, datetime):
        dt = datetime(dt.year, dt.month, dt.day)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt
