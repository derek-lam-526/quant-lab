"""Typed containers for factor research artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl


@dataclass(frozen=True)
class FactorSpec:
    """Configuration for one cross-sectional factor."""

    name: str
    lookback: int = 252
    direction: str = "higher"
    transform: str = "identity"
    winsorize_pct: float = 0.01
    zscore_method: str = "standard"
    rebalance_frequency: str = "monthly"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class FactorPanel:
    """Wide timestamp x symbol factor score panel plus metadata."""

    spec: FactorSpec
    scores: pl.DataFrame
    raw: pl.DataFrame | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ForwardReturnPanel:
    """Forward return labels keyed by horizon in trading days."""

    horizons: dict[int, pl.DataFrame]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FactorEvaluationResult:
    """Evaluation output for one factor and one forward return horizon."""

    factor_name: str
    horizon: int
    metrics: dict[str, float]
    ic_history: pl.DataFrame
    quantile_returns: pl.DataFrame
    quantile_transition: pl.DataFrame = field(default_factory=pl.DataFrame)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class FactorResearchResult:
    """Full factor research run output."""

    run_id: str
    universe: str
    panels: dict[str, FactorPanel]
    forward_returns: ForwardReturnPanel
    evaluations: list[FactorEvaluationResult]
    factor_correlation: pl.DataFrame
    output_dir: Path | None = None
    weights: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
