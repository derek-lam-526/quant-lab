"""Run management helpers for active trading runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quantlab.portfolio_lab.run_manager import is_trading_run_dir
from quantlab.run_ids import iter_run_dirs, resolve_run_reference, with_short_id
from quantlab.settings import settings


def trading_runs_dir(base: Path | None = None) -> Path:
    """Directory for trading-lab run artifacts."""
    return (base or settings.runs_dir) / "trading"


def resolve_trading_run(run_id: str, runs_dir: Path | None = None) -> Path:
    """Resolve a trading run from an absolute path, new layout, or legacy root layout."""
    base = runs_dir or settings.runs_dir
    return resolve_run_reference(
        run_id,
        lab="trading",
        search_dirs=[trading_runs_dir(base), base],
        is_run_dir=is_trading_run_dir,
        label="Trading run",
    )


def list_trading_runs(runs_dir: Path | None = None) -> list[dict[str, Any]]:
    """List saved trading runs with summary metadata."""
    base = runs_dir or settings.runs_dir
    runs = []
    for path in iter_run_dirs([trading_runs_dir(base), base], is_trading_run_dir):
        metrics_path = path / "metrics.json"
        config_path = path / "config.json"
        try:
            metrics = (
                json.loads(metrics_path.read_text(encoding="utf-8"))
                if metrics_path.exists()
                else {}
            )
            config = (
                json.loads(config_path.read_text(encoding="utf-8"))
                if config_path.exists()
                else {}
            )
            runs.append(
                with_short_id(
                    {
                        "run_id": path.name,
                        "path": str(path),
                        "strategy": config.get("strategy", ""),
                        "symbols": ",".join(config.get("symbols", [])),
                        "benchmark": config.get("benchmark", ""),
                        "cagr_pct": metrics.get("cagr_pct"),
                        "sharpe": metrics.get("sharpe"),
                        "max_drawdown_pct": metrics.get("max_drawdown_pct"),
                        "total_return_pct": metrics.get("total_return_pct"),
                        "has_report": (path / "report.html").exists(),
                    },
                    "trading",
                )
            )
        except Exception:
            pass
    return runs
