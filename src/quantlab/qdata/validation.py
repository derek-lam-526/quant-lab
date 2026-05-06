"""Data validation and quality checks for ingested bars."""

from __future__ import annotations

import logging
from typing import Optional

import polars as pl

from quantlab.qdata.schemas import DataCoverageReport, DataQualityIssue, DataSource, Timeframe

logger = logging.getLogger(__name__)

# Thresholds
MAX_DAILY_RETURN = 0.50     # Flag returns > 50% in a single day
MIN_PRICE = 0.01            # Flag prices below 1 cent
MAX_SPREAD_PCT = 0.20       # Flag OHLC spread > 20% of close


def validate_bars(
    df: pl.DataFrame,
    symbol: Optional[str] = None,
) -> tuple[pl.DataFrame, list[DataQualityIssue]]:
    """
    Run all quality checks on a bar DataFrame.
    Returns (cleaned_df, list_of_issues).
    Issues are logged but the cleaned df removes only clear errors.
    """
    issues: list[DataQualityIssue] = []
    clean = df.clone()

    symbols = [symbol] if symbol else df["symbol"].unique().to_list()

    for sym in symbols:
        sym_df = df.filter(pl.col("symbol") == sym) if len(symbols) > 1 else df

        # 1. Duplicate timestamps
        dupes = sym_df.filter(pl.col("timestamp").is_duplicated())
        if len(dupes) > 0:
            issues.append(DataQualityIssue(
                symbol=sym, issue_type="duplicate_timestamps", severity="error",
                description=f"{len(dupes)} duplicate timestamp(s) found",
                count=len(dupes),
                timestamps=dupes["timestamp"].to_list()[:10],
            ))
            # Keep last entry per duplicate
            clean = clean.unique(subset=["symbol", "timestamp", "timeframe"], keep="last")

        # 2. Non-positive prices
        bad_prices = sym_df.filter(
            (pl.col("close") <= 0) | (pl.col("open") <= 0) |
            (pl.col("high") <= 0) | (pl.col("low") <= 0)
        )
        if len(bad_prices) > 0:
            issues.append(DataQualityIssue(
                symbol=sym, issue_type="non_positive_price", severity="error",
                description=f"{len(bad_prices)} bar(s) with non-positive price",
                count=len(bad_prices),
                timestamps=bad_prices["timestamp"].to_list()[:10],
            ))
            clean = clean.filter(~(
                (pl.col("close") <= 0) | (pl.col("open") <= 0)
            ) | (pl.col("symbol") != sym))

        # 3. OHLC integrity: high < low
        bad_ohlc = sym_df.filter(pl.col("high") < pl.col("low"))
        if len(bad_ohlc) > 0:
            issues.append(DataQualityIssue(
                symbol=sym, issue_type="ohlc_integrity", severity="error",
                description=f"{len(bad_ohlc)} bar(s) where high < low",
                count=len(bad_ohlc),
                timestamps=bad_ohlc["timestamp"].to_list()[:10],
            ))

        # 4. Abnormal single-bar returns (flags only, does not remove)
        if "adjusted_close" in sym_df.columns and sym_df["adjusted_close"].null_count() < len(sym_df):
            returns = sym_df.with_columns(
                pl.col("adjusted_close").pct_change().alias("ret")
            ).filter(pl.col("ret").abs() > MAX_DAILY_RETURN)
            if len(returns) > 0:
                issues.append(DataQualityIssue(
                    symbol=sym, issue_type="abnormal_return", severity="warning",
                    description=f"{len(returns)} bar(s) with |return| > {MAX_DAILY_RETURN:.0%}",
                    count=len(returns),
                    timestamps=returns["timestamp"].to_list()[:10],
                ))

        # 5. Zero volume (flag only)
        zero_vol = sym_df.filter(pl.col("volume") == 0)
        if len(zero_vol) > 0:
            issues.append(DataQualityIssue(
                symbol=sym, issue_type="zero_volume", severity="warning",
                description=f"{len(zero_vol)} bar(s) with zero volume",
                count=len(zero_vol),
            ))

        # 6. Wide OHLC spread (potential bad tick)
        spread_check = sym_df.with_columns(
            ((pl.col("high") - pl.col("low")) / pl.col("close")).alias("spread_pct")
        ).filter(pl.col("spread_pct") > MAX_SPREAD_PCT)
        if len(spread_check) > 0:
            issues.append(DataQualityIssue(
                symbol=sym, issue_type="wide_spread", severity="warning",
                description=f"{len(spread_check)} bar(s) with H-L spread > {MAX_SPREAD_PCT:.0%}",
                count=len(spread_check),
                timestamps=spread_check["timestamp"].to_list()[:10],
            ))

    if issues:
        error_count = sum(1 for i in issues if i.severity == "error")
        warn_count = sum(1 for i in issues if i.severity == "warning")
        logger.warning(
            f"[Validation] {len(issues)} issue(s): {error_count} error(s), {warn_count} warning(s)"
        )

    return clean, issues


def compute_coverage(
    df: pl.DataFrame,
    source: DataSource,
    timeframe: Timeframe,
    issues: Optional[list[DataQualityIssue]] = None,
) -> list[DataCoverageReport]:
    """Build a coverage report for each symbol in the DataFrame."""
    reports = []

    summary = (
        df.group_by("symbol")
        .agg([
            pl.col("timestamp").min().alias("first_bar"),
            pl.col("timestamp").max().alias("last_bar"),
            pl.len().alias("total_bars"),
        ])
        .sort("symbol")
    )

    for row in summary.to_dicts():
        sym = row["symbol"]
        sym_issues = [i for i in (issues or []) if i.symbol == sym]
        reports.append(DataCoverageReport(
            symbol=sym,
            source=source,
            timeframe=timeframe,
            first_bar=row["first_bar"],
            last_bar=row["last_bar"],
            total_bars=row["total_bars"],
            expected_bars=None,
            coverage_pct=None,
            issues=sym_issues,
        ))

    return reports


def print_coverage_table(reports: list[DataCoverageReport]) -> None:
    """Print a rich-formatted coverage summary to terminal."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Data Coverage Summary", show_lines=True)
    table.add_column("Symbol", style="cyan bold")
    table.add_column("Source")
    table.add_column("TF")
    table.add_column("First Bar")
    table.add_column("Last Bar")
    table.add_column("Bars", justify="right")
    table.add_column("Issues", justify="right")

    for r in sorted(reports, key=lambda x: x.symbol):
        issue_text = str(len(r.issues)) if r.issues else "[green]0[/green]"
        if any(i.severity == "error" for i in r.issues):
            issue_text = f"[red]{len(r.issues)}[/red]"
        elif r.issues:
            issue_text = f"[yellow]{len(r.issues)}[/yellow]"

        table.add_row(
            r.symbol,
            r.source.value,
            r.timeframe.value,
            str(r.first_bar.date()) if r.first_bar else "—",
            str(r.last_bar.date()) if r.last_bar else "—",
            f"{r.total_bars:,}",
            issue_text,
        )

    console.print(table)
