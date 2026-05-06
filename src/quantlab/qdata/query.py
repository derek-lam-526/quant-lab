"""DuckDB query layer over the local Parquet data lake."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import duckdb
import polars as pl

from quantlab.settings import settings

logger = logging.getLogger(__name__)


class DataQuery:
    """
    SQL interface over the Parquet data lake via DuckDB.
    
    DuckDB reads Parquet files directly — no separate DB server needed.
    We create views for each dataset layer so queries look like SQL tables.
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or settings.data_dir
        self._con = duckdb.connect(database=":memory:")
        self._register_views()

    def _register_views(self) -> None:
        """Register each data lake layer as a DuckDB view."""
        layers = {
            "bronze_bars": self.data_dir / "bronze" / "bars",
            "silver_bars": self.data_dir / "silver" / "bars_clean",
            "silver_returns": self.data_dir / "silver" / "returns",
            "silver_prices": self.data_dir / "silver" / "adjusted_prices",
            "gold_features": self.data_dir / "gold" / "features",
            "gold_signals": self.data_dir / "gold" / "signals",
        }

        for view_name, path in layers.items():
            if path.exists() and list(path.rglob("*.parquet")):
                pattern = str(path / "**" / "*.parquet")
                try:
                    self._con.execute(
                        f"CREATE OR REPLACE VIEW {view_name} AS "
                        f"SELECT * FROM read_parquet('{pattern}', hive_partitioning=true, "
                        f"union_by_name=true)"
                    )
                    logger.debug(f"[DuckDB] Registered view: {view_name}")
                except Exception as e:
                    logger.warning(f"[DuckDB] Could not register view {view_name}: {e}")

    def refresh_views(self) -> None:
        """Re-register views (call after new data is ingested)."""
        self._register_views()

    def query(self, sql: str) -> pl.DataFrame:
        """Execute arbitrary SQL and return a Polars DataFrame."""
        try:
            result = self._con.execute(sql).pl()
            logger.debug(f"[DuckDB] Query returned {len(result):,} rows")
            return result
        except Exception as e:
            logger.error(f"[DuckDB] Query failed: {e}\nSQL: {sql}")
            raise

    # ── Convenience methods ───────────────────────────────────────────────────

    def get_bars(
        self,
        symbols: list[str],
        start: str,
        end: Optional[str] = None,
        timeframe: str = "1d",
        source: Optional[str] = None,
        layer: str = "silver_bars",
    ) -> pl.DataFrame:
        """Fetch OHLCV bars for given symbols and date range."""
        sym_list = ", ".join(f"'{s}'" for s in symbols)
        where = [
            f"symbol IN ({sym_list})",
            f"timestamp >= '{start}'",
            f"timeframe = '{timeframe}'",
        ]
        if end:
            where.append(f"timestamp <= '{end}'")
        if source:
            where.append(f"source = '{source}'")

        sql = f"""
            SELECT * FROM {layer}
            WHERE {' AND '.join(where)}
            ORDER BY symbol, timestamp
        """
        return self.query(sql)

    def get_returns(
        self,
        symbols: list[str],
        start: str,
        end: Optional[str] = None,
        timeframe: str = "1d",
    ) -> pl.DataFrame:
        """Fetch pre-computed returns."""
        return self.get_bars(symbols, start, end, timeframe, layer="silver_returns")

    def get_price_matrix(
        self,
        symbols: list[str],
        start: str,
        end: Optional[str] = None,
        price_col: str = "adjusted_close",
    ) -> pl.DataFrame:
        """
        Return a wide-format price matrix: columns = symbols, rows = dates.
        Useful for correlation, covariance, and portfolio calculations.
        """
        bars = self.get_bars(symbols, start, end, timeframe="1d")
        if bars.is_empty():
            return pl.DataFrame()

        return (
            bars.select(["timestamp", "symbol", price_col])
            .pivot(index="timestamp", on="symbol", values=price_col)
            .sort("timestamp")
        )

    def get_coverage_summary(self) -> pl.DataFrame:
        """Return a summary of data coverage for all symbols."""
        sql = """
            SELECT
                symbol,
                source,
                timeframe,
                MIN(timestamp) AS first_bar,
                MAX(timestamp) AS last_bar,
                COUNT(*) AS total_bars
            FROM silver_bars
            GROUP BY symbol, source, timeframe
            ORDER BY symbol, timeframe, source
        """
        try:
            return self.query(sql)
        except Exception:
            return pl.DataFrame()

    def execute_raw(self, sql: str) -> None:
        """Execute a statement without returning results (e.g. CREATE TABLE)."""
        self._con.execute(sql)

    def close(self) -> None:
        self._con.close()
