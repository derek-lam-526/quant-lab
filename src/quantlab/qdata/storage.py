"""Parquet-based storage layer for the local data lake."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import polars as pl

from quantlab.settings import settings

logger = logging.getLogger(__name__)


class DataStore:
    """
    Handles reading and writing Polars DataFrames as Parquet files.

    Directory conventions:
        bronze/bars/      — unified raw bars by source
        silver/bars_clean/ — validated, gap-checked bars
        silver/returns/   — computed returns
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or settings.data_dir
        settings.ensure_dirs()

    # ── Write ─────────────────────────────────────────────────────────────────

    def write_bars(
        self,
        df: pl.DataFrame,
        layer: str,           # "bronze", "silver", "gold"
        dataset: str,         # e.g. "bars", "bars_clean", "returns"
        mode: str = "append", # "append" | "overwrite"
    ) -> Path:
        """
        Write bars to the data lake.

        Partitioned by: source / symbol / year
        e.g. data/bronze/bars/source=yahoo/symbol=SPY/year=2023/bars.parquet
        """
        if df.is_empty():
            logger.warning(f"[Storage] Attempted to write empty DataFrame to {layer}/{dataset}")
            return self.data_dir / layer / dataset

        layer_dir = self.data_dir / layer / dataset
        layer_dir.mkdir(parents=True, exist_ok=True)

        # Add year column for partitioning
        df_with_year = df.with_columns(
            pl.col("timestamp").dt.year().alias("year")
        )

        # Group by source/symbol/year and write partition files
        written = 0
        for (source, symbol, year), partition in df_with_year.group_by(
            ["source", "symbol", "year"]
        ):
            part_dir = layer_dir / f"source={source}" / f"symbol={symbol}" / f"year={year}"
            part_dir.mkdir(parents=True, exist_ok=True)
            part_path = part_dir / "data.parquet"

            partition_clean = partition.drop("year")

            if mode == "append" and part_path.exists():
                existing = pl.read_parquet(part_path)
                merged = (
                    pl.concat([existing, partition_clean])
                    .unique(subset=["symbol", "timestamp", "timeframe"], keep="last")
                    .sort(["symbol", "timestamp"])
                )
                merged.write_parquet(part_path, compression="snappy")
            else:
                partition_clean.sort(["symbol", "timestamp"]).write_parquet(
                    part_path, compression="snappy"
                )

            written += len(partition_clean)

        logger.info(f"[Storage] Wrote {written:,} rows to {layer}/{dataset}")
        return layer_dir

    def write_dataframe(
        self, df: pl.DataFrame, path: Path, mode: str = "overwrite"
    ) -> None:
        """Write any DataFrame to a specific path."""
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append" and path.exists():
            existing = pl.read_parquet(path)
            df = pl.concat([existing, df]).unique(keep="last")
        df.write_parquet(path, compression="snappy")
        logger.debug(f"[Storage] Wrote {len(df):,} rows to {path}")

    # ── Read ──────────────────────────────────────────────────────────────────

    def read_bars(
        self,
        layer: str,
        dataset: str,
        symbols: Optional[list[str]] = None,
        source: Optional[str] = None,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
    ) -> pl.DataFrame:
        """
        Read bars from the data lake with optional partition filters.
        Uses glob to scan all matching Parquet files.
        """
        layer_dir = self.data_dir / layer / dataset
        if not layer_dir.exists():
            logger.warning(f"[Storage] Layer not found: {layer_dir}")
            return pl.DataFrame()

        # Build glob patterns based on filters
        source_glob = f"source={source}" if source else "source=*"
        symbol_glob = (
            "{" + ",".join(f"symbol={s}" for s in symbols) + "}"
            if symbols
            else "symbol=*"
        )
        year_glob = "year=*"

        pattern = str(layer_dir / source_glob / symbol_glob / year_glob / "data.parquet")

        try:
            df = pl.read_parquet(pattern, use_pyarrow=True)
        except Exception:
            # Fallback: scan all files manually
            all_files = list(layer_dir.rglob("data.parquet"))
            if not all_files:
                return pl.DataFrame()
            df = pl.concat([pl.read_parquet(f) for f in all_files])

        # Apply post-read filters
        if symbols:
            df = df.filter(pl.col("symbol").is_in(symbols))
        if source:
            df = df.filter(pl.col("source") == source)
        if start_year:
            df = df.filter(pl.col("timestamp").dt.year() >= start_year)
        if end_year:
            df = df.filter(pl.col("timestamp").dt.year() <= end_year)

        return df.sort(["symbol", "timestamp"])

    def list_available(self, layer: str, dataset: str) -> dict[str, list[str]]:
        """Returns {symbol: [years]} for all available partitions."""
        layer_dir = self.data_dir / layer / dataset
        result: dict[str, list[str]] = {}
        if not layer_dir.exists():
            return result

        for sym_dir in layer_dir.rglob("symbol=*"):
            sym = sym_dir.name.replace("symbol=", "")
            years = [d.name.replace("year=", "") for d in sym_dir.glob("year=*") if d.is_dir()]
            result.setdefault(sym, []).extend(years)

        return result
