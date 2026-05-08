"""Data-readiness diagnostics for alpha experiments."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from quantlab.alpha_lab.schemas import AlphaExperimentConfig
from quantlab.qdata.storage import DataStore
from quantlab.qdata.universe import load_universe


@dataclass(frozen=True)
class ResolvedUniverse:
    """Universe symbols and metadata resolved from config."""

    symbols: list[str]
    benchmark: str
    asset_classes: dict[str, str]
    max_weights: dict[str, float]


@dataclass
class DataCheckResult:
    """Alpha data-readiness output."""

    rows: pl.DataFrame
    summary: dict
    resolved_universe: ResolvedUniverse


def resolve_universe(config: AlphaExperimentConfig) -> ResolvedUniverse:
    """Resolve configured symbols, benchmark, asset classes, and caps."""

    universe = load_universe(config.universe)
    symbols = list(dict.fromkeys([*universe.symbols, *[s.upper() for s in config.symbols]]))
    benchmark = (config.benchmark or universe.benchmark).upper()
    asset_classes = {
        symbol: str(asset_class.value if hasattr(asset_class, "value") else asset_class)
        for symbol, asset_class in universe.asset_classes.items()
    }
    return ResolvedUniverse(
        symbols=symbols,
        benchmark=benchmark,
        asset_classes=asset_classes,
        max_weights={str(k): float(v) for k, v in universe.max_weight.items()},
    )


def run_data_check(
    config: AlphaExperimentConfig,
    *,
    store: DataStore | None = None,
) -> DataCheckResult:
    """Inspect local bar coverage and return actionable readiness diagnostics."""

    resolved = resolve_universe(config)
    store = store or DataStore()
    requested = list(dict.fromkeys([*resolved.symbols, resolved.benchmark]))
    bars = store.read_bars(layer=config.data_layer, dataset="bars", symbols=requested)
    if config.date_range.start:
        bars = bars.filter(pl.col("timestamp") >= pl.lit(config.date_range.start).str.to_datetime())
    if config.date_range.end:
        bars = bars.filter(pl.col("timestamp") <= pl.lit(config.date_range.end).str.to_datetime())

    present = set(bars["symbol"].unique().to_list()) if not bars.is_empty() else set()
    benchmark_dates = _dates_for(bars, resolved.benchmark)
    max_rows = 0
    if not bars.is_empty():
        max_rows = int(bars.group_by("symbol").agg(pl.len().alias("rows"))["rows"].max())

    rows = []
    for symbol in requested:
        sym = bars.filter(pl.col("symbol") == symbol) if symbol in present else pl.DataFrame()
        dates = _dates_for(bars, symbol)
        adjusted_coverage = 0.0
        duplicate_count = 0
        if not sym.is_empty():
            if "adjusted_close" in sym.columns:
                adjusted_coverage = float(1 - sym["adjusted_close"].null_count() / max(1, len(sym)))
            duplicate_count = int(
                sym.select(
                    pl.struct(["symbol", "timestamp", "timeframe"]).is_duplicated().sum()
                ).item()
            )
        overlap = (
            len(dates & benchmark_dates) / max(1, len(benchmark_dates)) if benchmark_dates else 0.0
        )
        rows.append(
            {
                "symbol": symbol,
                "present": symbol in present,
                "is_benchmark": symbol == resolved.benchmark,
                "first_bar": sym["timestamp"].min() if not sym.is_empty() else None,
                "last_bar": sym["timestamp"].max() if not sym.is_empty() else None,
                "total_bars": len(sym),
                "missing_vs_max": max(0, max_rows - len(sym)) if symbol in present else max_rows,
                "duplicate_bars": duplicate_count,
                "adjusted_close_coverage": adjusted_coverage,
                "benchmark_overlap": overlap,
                "asset_class": resolved.asset_classes.get(symbol, ""),
                "max_weight": resolved.max_weights.get(symbol),
                "status": _status(
                    symbol in present, len(sym), duplicate_count, adjusted_coverage, overlap
                ),
            }
        )
    frame = pl.DataFrame(rows)
    failures = (
        frame.filter(pl.col("status") == "fail").height if not frame.is_empty() else len(requested)
    )
    warnings = frame.filter(pl.col("status") == "warn").height if not frame.is_empty() else 0
    summary = {
        "universe": config.universe,
        "symbols": resolved.symbols,
        "benchmark": resolved.benchmark,
        "requested_count": len(requested),
        "present_count": len(present & set(requested)),
        "missing_symbols": [symbol for symbol in requested if symbol not in present],
        "failures": failures,
        "warnings": warnings,
        "passed": failures == 0,
        "min_required_history": _min_required_history(config),
        "too_small_for_quantiles": len(resolved.symbols) < int(config.bucket_policy.min_assets),
    }
    return DataCheckResult(rows=frame, summary=summary, resolved_universe=resolved)


def _dates_for(bars: pl.DataFrame, symbol: str) -> set:
    if bars.is_empty() or "symbol" not in bars.columns:
        return set()
    return set(bars.filter(pl.col("symbol") == symbol)["timestamp"].dt.date().to_list())


def _status(
    present: bool,
    rows: int,
    duplicate_count: int,
    adjusted_coverage: float,
    benchmark_overlap: float,
) -> str:
    if not present or rows < 20 or duplicate_count > 0:
        return "fail"
    if adjusted_coverage < 0.5 or benchmark_overlap < 0.8:
        return "warn"
    return "pass"


def _min_required_history(config: AlphaExperimentConfig) -> int:
    lookbacks = []
    for grid in config.factor_grid.values():
        for key in ("lookback", "slow"):
            value = grid.get(key)
            if isinstance(value, list):
                lookbacks.extend(int(v) for v in value)
            elif value is not None:
                lookbacks.append(int(value))
    lookbacks.append(int(config.backtest.get("lookback", 120)))
    lookbacks.extend(config.horizons)
    return max(lookbacks)
