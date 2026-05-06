"""Run management — save and load backtest results."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import polars as pl

from quantlab.portfolio_lab.backtest import BacktestResult
from quantlab.settings import settings

logger = logging.getLogger(__name__)


def save_run(result: BacktestResult, run_dir: Path | None = None) -> Path:
    """Persist a BacktestResult to disk as a timestamped run directory."""
    ts = datetime.now().strftime("%Y-%m-%dT%H-%M")
    slug = result.config.name.lower().replace(" ", "_").replace("/", "-")[:40]
    name = f"{ts}_{slug}_{result.model_name}"

    out = (run_dir or settings.runs_dir) / name
    out.mkdir(parents=True, exist_ok=True)

    # Metrics JSON
    metrics_clean = {
        k: v for k, v in result.metrics.items() if k != "benchmark"
    }
    metrics_clean["benchmark_metrics"] = result.metrics.get("benchmark", {})
    (out / "metrics.json").write_text(
        json.dumps(metrics_clean, indent=2, default=str), encoding="utf-8"
    )

    # Equity curve
    result.equity_curve.write_parquet(out / "equity_curve.parquet")

    # Weight history
    if not result.weight_history.is_empty():
        result.weight_history.write_parquet(out / "weights.parquet")

    # Trades
    if not result.trades.is_empty():
        result.trades.write_parquet(out / "trades.parquet")

    # Returns
    result.returns.write_parquet(out / "returns.parquet")

    optional_artifacts = {
        "turnover_history.parquet": result.turnover_history,
        "cost_history.parquet": result.cost_history,
        "rolling_metrics.parquet": result.rolling_metrics,
        "regime_history.parquet": result.regime_history,
        "contribution.parquet": result.contribution,
    }
    for filename, df in optional_artifacts.items():
        if df is not None and not df.is_empty():
            df.write_parquet(out / filename)

    logger.info(f"[RunManager] Saved run to {out}")
    return out


def list_runs(runs_dir: Path | None = None) -> list[dict]:
    """List all saved runs with their key metrics."""
    base = runs_dir or settings.runs_dir
    if not base.exists():
        return []

    runs = []
    for d in sorted(base.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        metrics_path = d / "metrics.json"
        if not metrics_path.exists():
            continue
        try:
            m = json.loads(metrics_path.read_text())
            runs.append({
                "run_id": d.name,
                "path": str(d),
                "cagr_pct": m.get("cagr_pct"),
                "sharpe": m.get("sharpe"),
                "max_drawdown_pct": m.get("max_drawdown_pct"),
                "total_return_pct": m.get("total_return_pct"),
            })
        except Exception:
            pass

    return runs


def load_run(run_id: str, runs_dir: Path | None = None) -> dict:
    """Load a run's metrics and equity curve by run_id."""
    base = runs_dir or settings.runs_dir
    run_path = base / run_id

    metrics = json.loads((run_path / "metrics.json").read_text())
    equity = pl.read_parquet(run_path / "equity_curve.parquet")

    result = {"run_id": run_id, "metrics": metrics, "equity_curve": equity}

    if (run_path / "weights.parquet").exists():
        result["weights"] = pl.read_parquet(run_path / "weights.parquet")
    if (run_path / "trades.parquet").exists():
        result["trades"] = pl.read_parquet(run_path / "trades.parquet")

    return result
