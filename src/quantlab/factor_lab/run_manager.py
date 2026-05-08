"""Persistence for factor research and optimization runs."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from quantlab.factor_lab.alphalens_bridge import build_alphalens_factor_data
from quantlab.factor_lab.constituents import build_factor_constituents
from quantlab.factor_lab.optimizer import FactorOptimizationResult
from quantlab.factor_lab.schemas import FactorResearchResult
from quantlab.settings import settings


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def factor_runs_dir(base: Path | None = None) -> Path:
    return (base or settings.runs_dir) / "factor"


def save_factor_research(result: FactorResearchResult, run_dir: Path | None = None) -> Path:
    """Persist factor research artifacts under runs/factor."""

    root = factor_runs_dir(run_dir)
    out = root / result.run_id
    out.mkdir(parents=True, exist_ok=True)

    metadata = {
        "run_id": result.run_id,
        "universe": result.universe,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "factors": [p.spec.name for p in result.panels.values()],
        "horizons": sorted(result.forward_returns.horizons),
        "weights": result.weights,
        "diagnostics": result.diagnostics,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")

    panels_dir = out / "panels"
    panels_dir.mkdir(exist_ok=True)
    for name, panel in result.panels.items():
        panel.scores.write_parquet(panels_dir / f"{name}_scores.parquet")
        if panel.raw is not None:
            panel.raw.write_parquet(panels_dir / f"{name}_raw.parquet")
        (panels_dir / f"{name}_spec.json").write_text(
            json.dumps(asdict(panel.spec), indent=2, default=_json_default),
            encoding="utf-8",
        )

    forward_dir = out / "forward_returns"
    forward_dir.mkdir(exist_ok=True)
    for horizon, frame in result.forward_returns.horizons.items():
        frame.write_parquet(forward_dir / f"{horizon}d.parquet")

    eval_dir = out / "evaluations"
    eval_dir.mkdir(exist_ok=True)
    eval_rows = []
    for ev in result.evaluations:
        slug = f"{ev.factor_name}_{ev.horizon}d"
        ev.ic_history.write_parquet(eval_dir / f"{slug}_ic.parquet")
        ev.quantile_returns.write_parquet(eval_dir / f"{slug}_quantiles.parquet")
        if not ev.quantile_transition.is_empty():
            ev.quantile_transition.write_parquet(eval_dir / f"{slug}_transition.parquet")
        row = {"factor": ev.factor_name, "horizon": ev.horizon, **ev.metrics}
        eval_rows.append(row)
    if eval_rows:
        pl.DataFrame(eval_rows).write_parquet(out / "evaluation_summary.parquet")
    alphalens_dir = out / "alphalens"
    alphalens_dir.mkdir(exist_ok=True)
    for name, panel in result.panels.items():
        quantiles = next(
            (
                int(ev.metadata.get("quantiles", 5))
                for ev in result.evaluations
                if ev.factor_name == name
            ),
            5,
        )
        factor_data = build_alphalens_factor_data(panel, result.forward_returns, quantiles=quantiles)
        if not factor_data.empty:
            pl.from_pandas(factor_data.reset_index()).write_parquet(
                alphalens_dir / f"{name}_factor_data.parquet"
            )
    constituents_dir = out / "constituents"
    constituents_dir.mkdir(exist_ok=True)
    for name, panel in result.panels.items():
        quantiles = next(
            (
                int(ev.metadata.get("quantiles", 5))
                for ev in result.evaluations
                if ev.factor_name == name
            ),
            5,
        )
        constituents = build_factor_constituents(
            panel,
            result.forward_returns,
            quantiles=quantiles,
        )
        if not constituents.is_empty():
            constituents.write_parquet(constituents_dir / f"{name}_constituents.parquet")
    if not result.factor_correlation.is_empty():
        result.factor_correlation.write_parquet(out / "factor_correlation.parquet")
    if result.weights:
        (out / "factor_weights.json").write_text(
            json.dumps({"weights": result.weights, "diagnostics": result.diagnostics}, indent=2, default=_json_default),
            encoding="utf-8",
        )
    result.output_dir = out
    return out


def save_factor_optimization(
    research: FactorResearchResult,
    optimization: FactorOptimizationResult,
    run_dir: Path | None = None,
) -> Path:
    """Attach optimization artifacts to a factor research result and persist it."""

    research.weights = optimization.weights
    research.diagnostics = {
        **research.diagnostics,
        "optimization": optimization.diagnostics,
        "factor_scores": optimization.factor_scores,
        "component_scores": optimization.component_scores,
        "fold_weights": optimization.fold_weights,
    }
    research.evaluations.extend(optimization.composite_evaluations)
    out = save_factor_research(research, run_dir)
    (out / "factor_weights.json").write_text(
        json.dumps({
            "weights": optimization.weights,
            "factor_scores": optimization.factor_scores,
            "component_scores": optimization.component_scores,
            "diagnostics": optimization.diagnostics,
            "fold_weights": optimization.fold_weights,
        }, indent=2, default=_json_default),
        encoding="utf-8",
    )
    return out


def resolve_factor_run(run_id: str, run_dir: Path | None = None) -> Path:
    """Resolve a factor run id or path."""

    candidate = Path(run_id)
    if candidate.exists():
        return candidate
    base = factor_runs_dir(run_dir)
    direct = base / run_id
    if direct.exists():
        return direct
    matches = sorted(base.glob(f"*{run_id}*")) if base.exists() else []
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No factor run found for '{run_id}'")
    raise FileNotFoundError(f"Multiple factor runs match '{run_id}': {[m.name for m in matches]}")


def list_factor_runs(run_dir: Path | None = None) -> list[dict[str, Any]]:
    """List saved factor runs with summary metadata."""
    base = factor_runs_dir(run_dir)
    if not base.exists():
        return []
    runs = []
    for path in sorted(base.iterdir(), reverse=True):
        if not path.is_dir():
            continue
        metadata_path = path / "metadata.json"
        if not metadata_path.exists():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            runs.append({
                "run_id": path.name,
                "path": str(path),
                "universe": metadata.get("universe", ""),
                "created_at": metadata.get("created_at", ""),
                "factors": ",".join(metadata.get("factors", [])),
                "horizons": ",".join(str(h) for h in metadata.get("horizons", [])),
                "has_report": (path / "report.html").exists(),
            })
        except Exception:
            pass
    return runs


def load_factor_weights(path_or_run: str | Path) -> dict[str, float]:
    """Load factor weights from JSON, a run directory, or return parsed JSON dict."""

    if isinstance(path_or_run, str):
        stripped = path_or_run.strip()
        if stripped.startswith("{"):
            payload = json.loads(stripped)
            weights = payload.get("weights", payload)
            return {str(k): float(v) for k, v in weights.items()}
    path = Path(path_or_run)
    if path.is_dir():
        path = path / "factor_weights.json"
    if not path.exists():
        path = resolve_factor_run(str(path_or_run)) / "factor_weights.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    weights = payload.get("weights", payload)
    return {str(k): float(v) for k, v in weights.items()}
