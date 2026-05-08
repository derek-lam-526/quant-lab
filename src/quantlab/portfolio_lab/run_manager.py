"""Run management — save and load backtest results."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import polars as pl

from quantlab.portfolio_lab.backtest import BacktestResult
from quantlab.settings import settings

logger = logging.getLogger(__name__)


def portfolio_runs_dir(base: Path | None = None) -> Path:
    """Directory for portfolio-lab run artifacts."""
    return (base or settings.runs_dir) / "portfolio"


def is_portfolio_run_dir(path: Path) -> bool:
    """Return True when a run directory contains portfolio-lab artifacts."""
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            return metadata.get("run_type") == "portfolio"
        except Exception:
            return False
    return (
        (path / "metrics.json").exists()
        and (path / "equity_curve.parquet").exists()
        and (path / "weights.parquet").exists()
    )


def is_trading_run_dir(path: Path) -> bool:
    """Return True when a run directory contains trading-lab artifacts."""
    config_path = path / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("lab_type") == "trading":
                return True
        except Exception:
            pass
    return (
        (path / "report.html").exists()
        and (path / "positions.parquet").exists()
        and (path / "signals.parquet").exists()
    )


def _unique_target(path: Path) -> Path:
    if not path.exists():
        return path
    for idx in range(1, 10_000):
        candidate = path.with_name(f"{path.name}_{idx}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find unique target for {path}")


def resolve_run_path(run_id: str, runs_dir: Path | None = None) -> Path:
    """Resolve a portfolio run from an absolute path, new layout, or legacy root layout."""
    direct = Path(run_id)
    base = runs_dir or settings.runs_dir
    candidates = [
        direct,
        portfolio_runs_dir(base) / run_id,
        base / run_id,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir() and is_portfolio_run_dir(candidate):
            return candidate
    matches = (
        sorted(portfolio_runs_dir(base).glob(f"*{run_id}*"))
        if portfolio_runs_dir(base).exists()
        else []
    )
    matches += sorted(base.glob(f"*{run_id}*")) if base.exists() else []
    matches = [m for m in matches if m.is_dir() and is_portfolio_run_dir(m)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise FileNotFoundError(f"Multiple portfolio runs match '{run_id}': {[m.name for m in matches]}")
    raise FileNotFoundError(f"Portfolio run not found: {run_id}")


def save_run(result: BacktestResult, run_dir: Path | None = None) -> Path:
    """Persist a BacktestResult to disk as a timestamped run directory."""
    ts = datetime.now().strftime("%Y-%m-%dT%H-%M")
    slug = result.config.name.lower().replace(" ", "_").replace("/", "-")[:40]
    name = f"{ts}_{slug}_{result.model_name}"

    out = (run_dir or portfolio_runs_dir()) / name
    out.mkdir(parents=True, exist_ok=True)

    # Metrics JSON
    metrics_clean = {
        k: v for k, v in result.metrics.items() if k != "benchmark"
    }
    metrics_clean["benchmark_metrics"] = result.metrics.get("benchmark", {})
    (out / "metrics.json").write_text(
        json.dumps(metrics_clean, indent=2, default=str), encoding="utf-8"
    )

    metadata = {
        "run_id": out.name,
        "run_type": "portfolio",
        "config": result.config.__dict__,
        "model": {
            "name": result.model_name,
            "params": result.model_params,
        },
        "artifacts": {
            "equity_curve": "equity_curve.parquet",
            "returns": "returns.parquet",
            "weights": "weights.parquet",
            "trades": "trades.parquet",
            "price_matrix": "price_matrix.parquet",
            "rebalance_history": "rebalance_history.parquet",
            "selection_history": "selection_history.parquet",
        },
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    # Equity curve
    result.equity_curve.write_parquet(out / "equity_curve.parquet")

    if result.price_matrix is not None and not result.price_matrix.is_empty():
        result.price_matrix.write_parquet(out / "price_matrix.parquet")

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
        "rebalance_history.parquet": result.rebalance_history,
        "selection_history.parquet": result.selection_history,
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
    scan_dirs = [portfolio_runs_dir(base), base]

    seen: set[Path] = set()
    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            continue
        for d in sorted(scan_dir.iterdir(), reverse=True):
            resolved = d.resolve()
            if resolved in seen or not d.is_dir():
                continue
            seen.add(resolved)
            if not is_portfolio_run_dir(d):
                continue
            metrics_path = d / "metrics.json"
            if not metrics_path.exists():
                continue
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                metadata_path = d / "metadata.json"
                metadata = (
                    json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata_path.exists()
                    else {}
                )
                config = metadata.get("config", {})
                model_info = metadata.get("model", {})
                runs.append({
                    "run_id": d.name,
                    "path": str(d),
                    "name": config.get("name", ""),
                    "model": model_info.get("name", ""),
                    "symbols": ",".join(config.get("symbols", [])),
                    "benchmark": config.get("benchmark", ""),
                    "cagr_pct": m.get("cagr_pct"),
                    "sharpe": m.get("sharpe"),
                    "max_drawdown_pct": m.get("max_drawdown_pct"),
                    "total_return_pct": m.get("total_return_pct"),
                    "has_report": (d / "report.html").exists(),
                })
            except Exception:
                pass
    return runs


def prune_runs(keep: int = 20, runs_dir: Path | None = None, dry_run: bool = True) -> list[dict]:
    """Return or remove older saved runs after keeping the newest N runs."""
    if keep < 0:
        raise ValueError("keep must be non-negative")
    runs = list_runs(runs_dir)
    to_remove = runs[keep:]
    if not dry_run:
        for run in to_remove:
            shutil.rmtree(run["path"], ignore_errors=True)
    return to_remove


def organize_runs(runs_dir: Path | None = None, dry_run: bool = True) -> list[dict]:
    """Move legacy root-level runs into lab-specific namespaces."""
    base = runs_dir or settings.runs_dir
    if not base.exists():
        return []

    namespaces = {"portfolio", "trading", "factor"}
    moves = []
    for path in sorted(base.iterdir(), reverse=True):
        if not path.is_dir() or path.name in namespaces:
            continue
        target_root: Path | None = None
        lab_type = "unknown"
        if is_portfolio_run_dir(path):
            target_root = portfolio_runs_dir(base)
            lab_type = "portfolio"
        elif is_trading_run_dir(path):
            target_root = base / "trading"
            lab_type = "trading"
        if target_root is None:
            continue

        target = _unique_target(target_root / path.name)
        moves.append({
            "run_id": path.name,
            "lab_type": lab_type,
            "source": str(path),
            "target": str(target),
        })
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
    return moves


def load_run(run_id: str, runs_dir: Path | None = None) -> dict:
    """Load a run's metrics and equity curve by run_id."""
    run_path = resolve_run_path(run_id, runs_dir)

    metrics = json.loads((run_path / "metrics.json").read_text())
    equity = pl.read_parquet(run_path / "equity_curve.parquet")

    result = {"run_id": run_id, "metrics": metrics, "equity_curve": equity}

    if (run_path / "weights.parquet").exists():
        result["weights"] = pl.read_parquet(run_path / "weights.parquet")
    if (run_path / "trades.parquet").exists():
        result["trades"] = pl.read_parquet(run_path / "trades.parquet")
    if (run_path / "selection_history.parquet").exists():
        result["selection_history"] = pl.read_parquet(run_path / "selection_history.parquet")

    return result
