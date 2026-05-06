"""Yahoo Finance data source — daily OHLCV bars via yfinance."""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Optional

import polars as pl
import yfinance as yf

from quantlab.qdata.schemas import DataFeed, DataSource, Timeframe
from quantlab.qdata.sources.base import BaseDataSource

logger = logging.getLogger(__name__)


class YahooDataSource(BaseDataSource):
    """Fetches daily adjusted bars from Yahoo Finance via yfinance."""

    @property
    def source_name(self) -> str:
        return "yahoo"

    def fetch_daily_bars(
        self,
        symbols: list[str],
        start: date | str,
        end: Optional[date | str] = None,
    ) -> pl.DataFrame:
        """
        Download daily adjusted OHLCV bars from Yahoo Finance.
        Returns canonical Polars DataFrame. Adjusted close is Yahoo's
        dividend & split adjusted price.
        """
        logger.info(f"[Yahoo] Fetching daily bars: {symbols} | {start} → {end or 'today'}")

        raw = yf.download(
            tickers=symbols,
            start=str(start),
            end=str(end) if end else None,
            auto_adjust=False,   # Keep both Close and Adj Close
            actions=False,
            progress=False,
            group_by="ticker",
        )

        if raw.empty:
            logger.warning(f"[Yahoo] No data returned for {symbols}")
            return pl.DataFrame(schema=self._bar_schema())

        frames = []
        for sym in symbols:
            try:
                df_sym = self._extract_symbol(raw, sym, len(symbols))
                if df_sym is None or df_sym.empty:
                    logger.warning(f"[Yahoo] Empty data for {sym}")
                    continue

                df_sym = df_sym.dropna(how="all")
                if df_sym.empty:
                    continue

                # Convert DatetimeIndex to tz-naive Python datetimes
                idx = df_sym.index
                if hasattr(idx, "tz") and idx.tz is not None:
                    idx = idx.tz_localize(None)
                timestamps = idx.to_pydatetime().tolist()

                pl_df = pl.DataFrame(
                    {
                        "symbol": [sym] * len(df_sym),
                        "timestamp": timestamps,
                        "timeframe": Timeframe.DAY_1.value,
                        "source": DataSource.YAHOO.value,
                        "feed": DataFeed.YAHOO.value,
                        "open": df_sym["Open"].values.tolist(),
                        "high": df_sym["High"].values.tolist(),
                        "low": df_sym["Low"].values.tolist(),
                        "close": df_sym["Close"].values.tolist(),
                        "adjusted_close": df_sym["Adj Close"].values.tolist(),
                        "volume": df_sym["Volume"].fillna(0).astype(int).values.tolist(),
                        "vwap": [None] * len(df_sym),
                        "trade_count": [None] * len(df_sym),
                        "currency": ["USD"] * len(df_sym),
                        "timezone": ["America/New_York"] * len(df_sym),
                    }
                ).with_columns(
                    [
                        pl.col("timestamp").cast(pl.Datetime("us")),
                        pl.col("vwap").cast(pl.Float64),
                        pl.col("trade_count").cast(pl.Int64),
                    ]
                )

                frames.append(pl_df)

            except Exception as e:
                logger.error(f"[Yahoo] Error processing {sym}: {e}", exc_info=True)
                continue

        if not frames:
            return pl.DataFrame(schema=self._bar_schema())

        result = pl.concat(frames).sort(["symbol", "timestamp"])
        logger.info(f"[Yahoo] Fetched {len(result):,} bars for {len(symbols)} symbol(s)")
        return result

    def fetch_intraday_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe,
        start: datetime | str,
        end: Optional[datetime | str] = None,
    ) -> pl.DataFrame:
        """
        Yahoo Finance intraday is limited to ~60 days. Use Alpaca for intraday.
        Included here for completeness and very short-window research.
        """
        interval_map = {
            Timeframe.MIN_1: "1m",
            Timeframe.MIN_5: "5m",
            Timeframe.MIN_15: "15m",
            Timeframe.MIN_30: "30m",
            Timeframe.HOUR_1: "1h",
        }
        interval = interval_map.get(timeframe)
        if interval is None:
            raise ValueError(f"Yahoo does not support intraday timeframe: {timeframe}")

        logger.warning(
            "[Yahoo] Intraday data is limited to ~60 days and may be unreliable. "
            "Consider using Alpaca for intraday research."
        )

        raw = yf.download(
            tickers=symbols,
            start=str(start),
            end=str(end) if end else None,
            interval=interval,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
        )

        if raw.empty:
            return pl.DataFrame(schema=self._bar_schema())

        frames = []
        for sym in symbols:
            try:
                df_sym = raw if len(symbols) == 1 else raw[sym]
                df_sym = df_sym.dropna(how="all")
                if df_sym.empty:
                    continue

                pl_df = pl.DataFrame(
                    {
                        "symbol": sym,
                        "timestamp": pl.Series(df_sym.index.to_pydatetime()),
                        "timeframe": timeframe.value,
                        "source": DataSource.YAHOO.value,
                        "feed": DataFeed.YAHOO.value,
                        "open": df_sym["Open"].values.tolist(),
                        "high": df_sym["High"].values.tolist(),
                        "low": df_sym["Low"].values.tolist(),
                        "close": df_sym["Close"].values.tolist(),
                        "adjusted_close": None,
                        "volume": df_sym["Volume"].fillna(0).astype(int).values.tolist(),
                        "vwap": None,
                        "trade_count": None,
                        "currency": "USD",
                        "timezone": "America/New_York",
                    }
                ).with_columns(
                    [
                        pl.col("adjusted_close").cast(pl.Float64),
                        pl.col("vwap").cast(pl.Float64),
                        pl.col("trade_count").cast(pl.Int64),
                    ]
                )
                frames.append(pl_df)
            except Exception as e:
                logger.error(f"[Yahoo] Intraday error for {sym}: {e}")

        return pl.concat(frames).sort(["symbol", "timestamp"]) if frames else pl.DataFrame(
            schema=self._bar_schema()
        )

    def fetch_metadata(self, symbols: list[str]) -> pl.DataFrame:
        """Fetch basic metadata from Yahoo Finance ticker info."""
        rows = []
        for sym in symbols:
            try:
                info = yf.Ticker(sym).info
                rows.append(
                    {
                        "symbol": sym,
                        "name": info.get("longName", info.get("shortName", "")),
                        "exchange": info.get("exchange", ""),
                        "currency": info.get("currency", "USD"),
                        "sector": info.get("sector", None),
                        "industry": info.get("industry", None),
                        "is_etf": info.get("quoteType", "") == "ETF",
                        "description": info.get("longBusinessSummary", "")[:500],
                    }
                )
            except Exception as e:
                logger.warning(f"[Yahoo] Metadata error for {sym}: {e}")
                rows.append({"symbol": sym, "name": "", "exchange": "", "currency": "USD",
                             "sector": None, "industry": None, "is_etf": False, "description": ""})

        return pl.DataFrame(rows)

    @staticmethod
    def _extract_symbol(raw: "pd.DataFrame", sym: str, n_symbols: int) -> "pd.DataFrame | None":
        """
        Extract a single symbol's OHLCV data from yfinance download output.

        yfinance v0.2+ multi-ticker format: columns are MultiIndex (Price, Ticker)
        e.g. ('Open', 'SPY'), ('Close', 'SPY'), ...

        Single-ticker format: flat columns ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        """
        import pandas as pd

        if n_symbols == 1:
            return raw

        cols = raw.columns
        # New yfinance format: MultiIndex with (Price, Ticker) ordering
        if isinstance(cols, pd.MultiIndex):
            level_0 = cols.get_level_values(0).tolist()
            level_1 = cols.get_level_values(1).tolist()

            # Check if tickers are in level 1 (new format: Price x Ticker)
            if sym in level_1:
                df_sym = raw.xs(sym, axis=1, level=1)
                return df_sym
            # Or level 0 (old format: Ticker x Price)
            elif sym in level_0:
                return raw[sym]
            else:
                return None
        else:
            # Flat columns — single ticker
            return raw

    @staticmethod
    def _bar_schema() -> dict:
        return {
            "symbol": pl.Utf8,
            "timestamp": pl.Datetime("us"),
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
