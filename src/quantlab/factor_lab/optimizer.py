"""Robust factor weight selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from quantlab.factor_lab.preprocessing import price_columns
from quantlab.factor_lab.research import (
    compute_forward_returns,
    evaluate_composite,
    evaluate_factor,
    factor_correlation_matrix,
)
from quantlab.factor_lab.schemas import FactorEvaluationResult, FactorPanel


@dataclass
class FactorOptimizationResult:
    """Output of robust factor-weight optimization."""

    weights: dict[str, float]
    factor_scores: dict[str, float]
    component_scores: dict[str, dict[str, float]]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    fold_weights: list[dict[str, Any]] = field(default_factory=list)
    composite_evaluations: list[FactorEvaluationResult] = field(default_factory=list)


def _normalize(values: dict[str, float], *, higher_good: bool = True) -> dict[str, float]:
    keys = list(values)
    arr = np.array([float(values[k]) for k in keys], dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if not higher_good:
        arr = -arr
    if np.max(arr) - np.min(arr) <= 1e-12:
        norm = np.ones_like(arr)
    else:
        norm = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))
    return {k: float(v) for k, v in zip(keys, norm)}


def robust_factor_scores(
    evaluations: list[FactorEvaluationResult],
    correlation: pl.DataFrame | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Score factors using the default robust blended objective."""

    factors = sorted({e.factor_name for e in evaluations})
    raw: dict[str, dict[str, float]] = {}
    for factor in factors:
        evs = [e for e in evaluations if e.factor_name == factor]
        raw[factor] = {
            "icir": float(np.mean([e.metrics.get("icir", 0.0) for e in evs])),
            "spread_sharpe": float(np.mean([e.metrics.get("spread_sharpe", 0.0) for e in evs])),
            "stability": float(np.mean([e.metrics.get("hit_rate", 0.0) for e in evs])),
            "drawdown_control": float(np.mean([1 + e.metrics.get("max_drawdown", 0.0) for e in evs])),
            "turnover": float(np.mean([e.metrics.get("turnover", 0.0) for e in evs])),
            "correlation_penalty": 0.0,
        }

    if correlation is not None and not correlation.is_empty():
        for factor in factors:
            if factor not in correlation.columns:
                continue
            row = correlation.filter(pl.col("factor") == factor)
            if row.is_empty():
                continue
            vals = [abs(float(row[col][0])) for col in factors if col != factor and col in row.columns]
            raw[factor]["correlation_penalty"] = float(np.nanmean(vals)) if vals else 0.0

    normalized = {
        "icir": _normalize({f: raw[f]["icir"] for f in factors}),
        "spread_sharpe": _normalize({f: raw[f]["spread_sharpe"] for f in factors}),
        "stability": _normalize({f: raw[f]["stability"] for f in factors}),
        "drawdown_control": _normalize({f: raw[f]["drawdown_control"] for f in factors}),
        "turnover": _normalize({f: raw[f]["turnover"] for f in factors}, higher_good=False),
        "correlation_penalty": _normalize(
            {f: raw[f]["correlation_penalty"] for f in factors},
            higher_good=False,
        ),
    }
    scores = {}
    components = {}
    for factor in factors:
        components[factor] = {
            "icir": normalized["icir"][factor],
            "spread_sharpe": normalized["spread_sharpe"][factor],
            "stability": normalized["stability"][factor],
            "drawdown_control": normalized["drawdown_control"][factor],
            "turnover_penalty": normalized["turnover"][factor],
            "correlation_penalty": normalized["correlation_penalty"][factor],
            "raw_icir": raw[factor]["icir"],
            "raw_spread_sharpe": raw[factor]["spread_sharpe"],
            "raw_turnover": raw[factor]["turnover"],
        }
        scores[factor] = (
            0.30 * components[factor]["icir"]
            + 0.25 * components[factor]["spread_sharpe"]
            + 0.20 * components[factor]["stability"]
            + 0.15 * components[factor]["drawdown_control"]
            + 0.05 * components[factor]["turnover_penalty"]
            + 0.05 * components[factor]["correlation_penalty"]
        )
    return scores, components


def weights_from_scores(scores: dict[str, float]) -> dict[str, float]:
    """Convert non-negative robust scores to weights summing to 1."""

    clipped = {k: max(float(v), 0.0) for k, v in scores.items()}
    total = sum(clipped.values())
    if total <= 0:
        return {k: 1.0 / len(clipped) for k in clipped}
    return {k: v / total for k, v in clipped.items()}


def _filter_frame_by_index(df: pl.DataFrame, start: int, end: int) -> pl.DataFrame:
    return df.slice(start, max(0, end - start))


def optimize_factor_weights(
    panels: dict[str, FactorPanel],
    prices: pl.DataFrame,
    *,
    horizons: list[int],
    train_window: int = 756,
    test_window: int = 252,
    objective: str = "robust",
    quantiles: int = 5,
    cost_bps: float = 0.0,
) -> FactorOptimizationResult:
    """Optimize non-negative factor weights using walk-forward validation."""

    if objective != "robust":
        raise ValueError("Only objective='robust' is supported in v1")

    n_rows = len(prices)
    if n_rows == 0:
        raise ValueError("Cannot optimize factor weights on empty prices")
    folds = []
    start = 0
    while start + max(60, train_window // 4) < n_rows:
        train_end = min(start + train_window, n_rows)
        test_end = min(train_end + test_window, n_rows)
        if train_end - start < 60:
            break
        folds.append((start, train_end, test_end))
        if test_end >= n_rows:
            break
        start += test_window
    if not folds:
        folds = [(0, n_rows, n_rows)]

    all_fold_weights = []
    fold_records = []
    composite_evals: list[FactorEvaluationResult] = []
    for fold_idx, (train_start, train_end, test_end) in enumerate(folds, 1):
        train_panels = {
            name: FactorPanel(
                spec=panel.spec,
                raw=_filter_frame_by_index(panel.raw, train_start, train_end) if panel.raw is not None else None,
                scores=_filter_frame_by_index(panel.scores, train_start, train_end),
                metadata=panel.metadata,
            )
            for name, panel in panels.items()
        }
        train_prices = _filter_frame_by_index(prices, train_start, train_end)
        train_forward = compute_forward_returns(train_prices, horizons)
        train_evals = [
            evaluate_factor(
                panel,
                train_forward.horizons[horizon],
                horizon=horizon,
                quantiles=quantiles,
                cost_bps=cost_bps,
            )
            for panel in train_panels.values()
            for horizon in horizons
        ]
        scores, components = robust_factor_scores(train_evals, factor_correlation_matrix(train_panels))
        weights = weights_from_scores(scores)
        all_fold_weights.append(weights)

        test_start = train_end
        if test_end > test_start:
            test_panels = {
                name: FactorPanel(
                    spec=panel.spec,
                    raw=_filter_frame_by_index(panel.raw, test_start, test_end) if panel.raw is not None else None,
                    scores=_filter_frame_by_index(panel.scores, test_start, test_end),
                    metadata=panel.metadata,
                )
                for name, panel in panels.items()
            }
            test_prices = _filter_frame_by_index(prices, test_start, test_end)
            test_forward = compute_forward_returns(test_prices, horizons)
            primary_horizon = horizons[0]
            composite_evals.append(evaluate_composite(
                test_panels,
                weights,
                test_forward,
                horizon=primary_horizon,
                quantiles=quantiles,
                cost_bps=cost_bps,
            ))

        ts = prices["timestamp"].to_list()
        fold_records.append({
            "fold": fold_idx,
            "train_start": str(ts[train_start]) if train_start < len(ts) else "",
            "train_end": str(ts[train_end - 1]) if train_end - 1 < len(ts) else "",
            "test_end": str(ts[test_end - 1]) if test_end > test_start and test_end - 1 < len(ts) else "",
            "weights": weights,
            "scores": scores,
            "components": components,
        })

    factors = list(panels)
    avg = {
        factor: float(np.mean([fold.get(factor, 0.0) for fold in all_fold_weights]))
        for factor in factors
    }
    weights = weights_from_scores(avg)

    # Recompute full-sample diagnostics for the final weights.
    forward = compute_forward_returns(prices, horizons)
    full_evals = [
        evaluate_factor(
            panel,
            forward.horizons[horizon],
            horizon=horizon,
            quantiles=quantiles,
            cost_bps=cost_bps,
        )
        for panel in panels.values()
        for horizon in horizons
    ]
    final_scores, final_components = robust_factor_scores(full_evals, factor_correlation_matrix(panels))
    composite_full = [
        evaluate_composite(panels, weights, forward, horizon=h, quantiles=quantiles, cost_bps=cost_bps)
        for h in horizons
    ]
    diagnostics = {
        "objective": objective,
        "train_window": train_window,
        "test_window": test_window,
        "horizons": horizons,
        "quantiles": quantiles,
        "cost_bps": cost_bps,
        "columns": price_columns(prices),
        "fold_count": len(folds),
    }
    return FactorOptimizationResult(
        weights=weights,
        factor_scores=final_scores,
        component_scores=final_components,
        diagnostics=diagnostics,
        fold_weights=fold_records,
        composite_evaluations=composite_full + composite_evals,
    )
