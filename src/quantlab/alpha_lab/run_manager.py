"""Persistence helpers for alpha experiment runs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from quantlab.run_ids import iter_run_dirs, resolve_run_reference, short_run_id, with_short_id
from quantlab.settings import settings


def alpha_runs_dir(base: Path | None = None) -> Path:
    """Directory for alpha experiment run artifacts."""

    return (base or settings.runs_dir) / "alpha"


def is_alpha_run_dir(path: Path) -> bool:
    metadata_path = path / "metadata.json"
    if not path.is_dir() or not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return metadata.get("run_type") == "alpha"
    except Exception:
        return False


def create_alpha_run_dir(name: str, base: Path | None = None) -> Path:
    """Create a timestamped alpha run directory."""

    slug = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name.lower())[:48]
    run_id = f"{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}_{slug}"
    out = alpha_runs_dir(base) / run_id
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_alpha_metadata(
    run_path: Path,
    *,
    name: str,
    config: dict[str, Any],
    artifacts: dict[str, str],
    config_path: str | None = None,
) -> None:
    metadata = {
        "run_id": run_path.name,
        "short_id": short_run_id("alpha", run_path.name),
        "run_type": "alpha",
        "name": name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": config_path,
        "config": config,
        "artifacts": artifacts,
    }
    (run_path / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )


def resolve_alpha_run(run_id: str, runs_dir: Path | None = None) -> Path:
    """Resolve an alpha run from id, partial id, or path."""

    return resolve_run_reference(
        run_id,
        lab="alpha",
        search_dirs=[alpha_runs_dir(runs_dir)],
        is_run_dir=is_alpha_run_dir,
        label="Alpha run",
    )


def list_alpha_runs(runs_dir: Path | None = None) -> list[dict[str, Any]]:
    """List alpha runs with headline metrics."""

    base = alpha_runs_dir(runs_dir)
    if not base.exists():
        return []
    rows = []
    for path in iter_run_dirs([base], is_alpha_run_dir):
        try:
            metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            approval = (
                json.loads((path / "approval.json").read_text(encoding="utf-8"))
                if (path / "approval.json").exists()
                else {}
            )
            summary = (
                pl.read_parquet(path / "summary.parquet").row(0, named=True)
                if (path / "summary.parquet").exists()
                else {}
            )
            config = metadata.get("config", {})
            bucket_policy = config.get("bucket_policy", {})
            method = bucket_policy.get("method")
            weighting = _portfolio_weighting(str(method)) if method else None
            rows.append(
                with_short_id(
                    {
                        "run_id": path.name,
                        "path": str(path),
                        "name": metadata.get("name", ""),
                        "universe": config.get("universe", ""),
                        "benchmark": config.get("benchmark", ""),
                        "method": method,
                        "weighting": weighting,
                        "config_path": metadata.get("config_path"),
                        "sharpe": summary.get("sharpe"),
                        "cagr_pct": summary.get("cagr_pct"),
                        "max_drawdown_pct": summary.get("max_drawdown_pct"),
                        "holdout_sharpe": summary.get("holdout_sharpe"),
                        "approved": approval.get("status") == "approved",
                        "passed": approval.get("passed"),
                        "has_report": (path / "report.html").exists(),
                    },
                    "alpha",
                )
            )
        except Exception:
            continue
    return rows


def _portfolio_weighting(method: str) -> str:
    return {
        "long_only_top_k": "top_k",
        "top_k": "top_k",
        "top_quantile": "top_quantile",
        "score_weighted": "score_weighted",
        "softmax": "softmax",
        "sector_neutral_top_k": "top_k",
        "long_short_quantiles": "top_quantile",
    }.get(method, "top_k")
