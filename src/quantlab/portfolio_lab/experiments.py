"""Walk-forward portfolio experiment runner."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.models.base import AllocationModel
from quantlab.portfolio_lab.run_manager import portfolio_runs_dir


@dataclass
class PortfolioExperimentCandidate:
    """One model and parameter combination to evaluate out of sample."""

    name: str
    model_factory: Callable[[], AllocationModel]
    lookback: int
    rebalance_frequency: str
    slippage_bps: float = 5.0
    metadata: dict = field(default_factory=dict)


@dataclass
class PortfolioExperimentResult:
    """Saved output from a walk-forward portfolio sweep."""

    run_id: str
    path: Path
    summary: pl.DataFrame
    folds: pl.DataFrame


def run_walk_forward_sweep(
    price_matrix: pl.DataFrame,
    *,
    base_config: BacktestConfig,
    candidates: list[PortfolioExperimentCandidate],
    train_window: int = 756,
    test_window: int = 252,
    output_dir: Path | None = None,
) -> PortfolioExperimentResult:
    """Evaluate portfolio candidates on rolling out-of-sample windows."""

    timestamps = price_matrix.sort("timestamp")["timestamp"].to_list()
    folds = _folds(len(timestamps), train_window, test_window)
    if not folds:
        raise ValueError("Not enough rows for walk-forward sweep")

    backtester = PortfolioBacktester(price_matrix)
    fold_rows: list[dict] = []
    for candidate in candidates:
        for fold_idx, train_start, train_end, test_start, test_end in folds:
            cfg = _candidate_config(
                base_config,
                candidate,
                start_date=str(timestamps[test_start])[:10],
                end_date=str(timestamps[test_end - 1])[:10],
            )
            result = backtester.run(cfg, candidate.model_factory())
            fold_rows.append({
                "candidate": candidate.name,
                "fold": fold_idx,
                "train_start": str(timestamps[train_start])[:10],
                "train_end": str(timestamps[train_end - 1])[:10],
                "test_start": str(timestamps[test_start])[:10],
                "test_end": str(timestamps[test_end - 1])[:10],
                "lookback": candidate.lookback,
                "rebalance_frequency": candidate.rebalance_frequency,
                "slippage_bps": candidate.slippage_bps,
                "cagr_pct": result.metrics.get("cagr_pct", 0.0),
                "sharpe": result.metrics.get("sharpe", 0.0),
                "sortino": result.metrics.get("sortino", 0.0),
                "max_drawdown_pct": result.metrics.get("max_drawdown_pct", 0.0),
                "total_turnover_pct": result.metrics.get("total_turnover_pct", 0.0),
                "rebalance_cost_pct": result.metrics.get("rebalance_cost_pct", 0.0),
                "information_ratio": result.metrics.get("information_ratio", 0.0),
                "metadata": json.dumps(candidate.metadata, sort_keys=True),
            })

    folds_df = pl.DataFrame(fold_rows)
    summary_df = _summarize(folds_df)
    run_id = f"{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}_{base_config.name}_sweep"
    out = (output_dir or portfolio_runs_dir()) / run_id
    out.mkdir(parents=True, exist_ok=True)
    folds_df.write_parquet(out / "folds.parquet")
    summary_df.write_parquet(out / "summary.parquet")
    (out / "summary.csv").write_text(summary_df.write_csv(), encoding="utf-8")
    (out / "metadata.json").write_text(
        json.dumps({
            "run_id": run_id,
            "run_type": "portfolio_experiment",
            "config": base_config.__dict__,
            "train_window": train_window,
            "test_window": test_window,
            "candidate_count": len(candidates),
            "fold_count": len(folds),
        }, indent=2, default=str),
        encoding="utf-8",
    )
    return PortfolioExperimentResult(run_id=run_id, path=out, summary=summary_df, folds=folds_df)


def _folds(
    n_rows: int,
    train_window: int,
    test_window: int,
) -> list[tuple[int, int, int, int, int]]:
    out = []
    start = 0
    idx = 1
    while start + train_window + max(20, min(test_window, 60)) <= n_rows:
        train_end = min(start + train_window, n_rows)
        test_start = train_end
        test_end = min(test_start + test_window, n_rows)
        if test_end - test_start < 20:
            break
        out.append((idx, start, train_end, test_start, test_end))
        if test_end >= n_rows:
            break
        start += test_window
        idx += 1
    return out


def _candidate_config(
    base: BacktestConfig,
    candidate: PortfolioExperimentCandidate,
    *,
    start_date: str,
    end_date: str,
) -> BacktestConfig:
    values = dict(base.__dict__)
    values.update({
        "name": f"{base.name}_{candidate.name}",
        "start_date": start_date,
        "end_date": end_date,
        "allocation_lookback": candidate.lookback,
        "rebalance_frequency": candidate.rebalance_frequency,
        "slippage_bps": candidate.slippage_bps,
    })
    return BacktestConfig(**values)


def _summarize(folds: pl.DataFrame) -> pl.DataFrame:
    if folds.is_empty():
        return folds
    summary = (
        folds.group_by("candidate")
        .agg([
            pl.len().alias("folds"),
            pl.col("cagr_pct").mean().alias("mean_cagr_pct"),
            pl.col("cagr_pct").median().alias("median_cagr_pct"),
            pl.col("sharpe").mean().alias("mean_sharpe"),
            pl.col("sharpe").median().alias("median_sharpe"),
            pl.col("sortino").median().alias("median_sortino"),
            pl.col("max_drawdown_pct").min().alias("worst_drawdown_pct"),
            pl.col("total_turnover_pct").median().alias("median_turnover_pct"),
            pl.col("rebalance_cost_pct").median().alias("median_cost_pct"),
            pl.col("information_ratio").median().alias("median_information_ratio"),
        ])
        .with_columns(
            (
                pl.col("median_sharpe")
                + pl.col("median_information_ratio") * 0.25
                + pl.col("median_cagr_pct") / 100
                + pl.col("worst_drawdown_pct") / 100
                - pl.col("median_turnover_pct") / 1000
            ).alias("robust_score")
        )
        .sort("robust_score", descending=True)
    )
    ranks = np.arange(1, len(summary) + 1)
    return summary.with_columns(pl.Series("rank", ranks))
