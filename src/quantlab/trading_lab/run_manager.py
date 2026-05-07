"""Run management helpers for active trading runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quantlab.portfolio_lab.run_manager import is_trading_run_dir
from quantlab.settings import settings


def trading_runs_dir(base: Path | None = None) -> Path:
    """Directory for trading-lab run artifacts."""
    return (base or settings.runs_dir) / "trading"


def resolve_trading_run(run_id: str, runs_dir: Path | None = None) -> Path:
    """Resolve a trading run from an absolute path, new layout, or legacy root layout."""
    direct = Path(run_id)
    base = runs_dir or settings.runs_dir
    candidates = [
        direct,
        trading_runs_dir(base) / run_id,
        base / run_id,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and is_trading_run_dir(candidate):
            return candidate
    matches = sorted(trading_runs_dir(base).glob(f"*{run_id}*")) if trading_runs_dir(base).exists() else []
    matches += sorted(base.glob(f"*{run_id}*")) if base.exists() else []
    matches = [m for m in matches if m.is_dir() and is_trading_run_dir(m)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Trading run not found: {run_id}")
    raise FileNotFoundError(f"Multiple trading runs match '{run_id}': {[m.name for m in matches]}")


def list_trading_runs(runs_dir: Path | None = None) -> list[dict[str, Any]]:
    """List saved trading runs with summary metadata."""
    base = runs_dir or settings.runs_dir
    scan_dirs = [trading_runs_dir(base), base]
    seen: set[Path] = set()
    runs = []
    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.iterdir(), reverse=True):
            resolved = path.resolve()
            if resolved in seen or not path.is_dir() or not is_trading_run_dir(path):
                continue
            seen.add(resolved)
            metrics_path = path / "metrics.json"
            config_path = path / "config.json"
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
                config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
                runs.append({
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
                })
            except Exception:
                pass
    return runs
