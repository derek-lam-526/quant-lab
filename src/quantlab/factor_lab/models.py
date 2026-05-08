"""
Allocation models that use factor scores for portfolio construction.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import polars as pl

from quantlab.factor_lab.library import (
    combine_factor_panels,
    compute_factor_panels,
    default_factor_specs,
)
from quantlab.factor_lab.run_manager import load_factor_weights
from quantlab.factor_lab.schemas import FactorSpec
from quantlab.portfolio_lab.allocations import AllocationModel

logger = logging.getLogger(__name__)


class MultiFactorModel(AllocationModel):
    """
    Constructs a portfolio by scoring assets across multiple factors and
    allocating to the top quartile/decile (long-only).
    """

    def __init__(
        self,
        factors: dict[str, float] | None = None,
        factor_weights: dict[str, float] | str | Path | None = None,
        top_k: int = 5,
        top_quantile: float = 0.3,
        lookback: int = 252,
        weighting: str = "top_k",
        max_weight: float | None = None,
        benchmark: str | None = None,
        factor_specs: list[FactorSpec] | None = None,
    ) -> None:
        """
        factors: dict mapping factor name to its weight.
                 Supported: 'momentum', 'low_vol', 'trend'
        factor_weights: explicit dict, JSON, weights file, or saved factor run directory.
        top_k: Number of top-scoring assets to hold.
        top_quantile: Fraction of assets to hold when weighting='top_quantile'.
        lookback: Base lookback period.
        weighting: top_k | top_quantile | softmax | score_weighted.
        max_weight: Optional long-only maximum asset weight after scoring.
        """
        if factor_weights is not None:
            if isinstance(factor_weights, dict):
                factors = {str(k): float(v) for k, v in factor_weights.items()}
            else:
                factors = load_factor_weights(factor_weights)
        self.factors = factors or {"momentum": 0.5, "low_vol": 0.3, "trend": 0.2}
        self.top_k = top_k
        self.top_quantile = top_quantile
        self.lookback = lookback
        self.weighting = weighting
        self.max_weight = max_weight
        self.benchmark = benchmark
        self.factor_specs = factor_specs
        self.last_selection_diagnostics: list[dict] = []

    @property
    def name(self) -> str:
        f_str = "_".join(self.factors.keys())
        return f"multifactor_{f_str}"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        cols = self._price_cols(prices)
        self.last_selection_diagnostics = []
        if len(prices) < self.lookback:
            # Fall back to equal weight if not enough data
            weights = {c: 1.0 / len(cols) for c in cols}
            self.last_selection_diagnostics = _selection_diagnostics(
                symbols=cols,
                factor_scores={},
                composite_scores={},
                weights=weights,
                selected=set(cols),
                weighting=self.weighting,
            )
            return weights

        active_names = [name for name, weight in self.factors.items() if float(weight) > 0]
        if not active_names:
            weights = {c: 1.0 / len(cols) for c in cols}
            self.last_selection_diagnostics = _selection_diagnostics(
                symbols=cols,
                factor_scores={},
                composite_scores={},
                weights=weights,
                selected=set(cols),
                weighting=self.weighting,
            )
            return weights

        try:
            specs = (
                [spec for spec in self.factor_specs if spec.name in active_names]
                if self.factor_specs is not None
                else default_factor_specs(active_names, lookback=self.lookback)
            )
            if not specs:
                raise ValueError("no active factor specs resolved")
            panels = compute_factor_panels(prices, specs, benchmark=self.benchmark)
            composite_df = combine_factor_panels(panels, self.factors)
        except Exception as exc:
            logger.warning("[MultiFactor] Factor computation failed; falling back to equal weight: %s", exc)
            return {c: 1.0 / len(cols) for c in cols}
        
        # Get the latest scores
        latest_scores = composite_df.select(cols).row(-1)
        
        # Identify the top K assets
        score_dict = {cols[i]: latest_scores[i] for i in range(len(cols))}
        
        # Filter out NaNs
        valid_scores = {k: v for k, v in score_dict.items() if not np.isnan(v)}
        
        if not valid_scores:
            weights = {c: 1.0 / len(cols) for c in cols}
            self.last_selection_diagnostics = _selection_diagnostics(
                symbols=cols,
                factor_scores={},
                composite_scores={},
                weights=weights,
                selected=set(cols),
                weighting=self.weighting,
            )
            return weights

        sorted_assets = sorted(valid_scores.items(), key=lambda x: x[1], reverse=True)
        selected: list[str] = []
        if self.weighting == "top_k":
            selected = [a[0] for a in sorted_assets[: max(1, min(self.top_k, len(sorted_assets)))]]
            weights = {c: (1.0 / len(selected) if c in selected else 0.0) for c in cols}
        elif self.weighting == "top_quantile":
            k = max(1, math.ceil(len(sorted_assets) * self.top_quantile))
            selected = [a[0] for a in sorted_assets[:k]]
            weights = {c: (1.0 / len(selected) if c in selected else 0.0) for c in cols}
        elif self.weighting == "softmax":
            score_arr = np.array([valid_scores.get(c, np.nan) for c in cols], dtype=float)
            finite = np.isfinite(score_arr)
            if finite.sum() == 0:
                return {c: 1.0 / len(cols) for c in cols}
            shifted = score_arr[finite] - np.max(score_arr[finite])
            exp_scores = np.exp(shifted)
            soft = exp_scores / exp_scores.sum()
            weights = {c: 0.0 for c in cols}
            for c, w in zip(np.array(cols)[finite], soft):
                weights[str(c)] = float(w)
        elif self.weighting == "score_weighted":
            positive = {k: max(v, 0.0) for k, v in valid_scores.items()}
            total = sum(positive.values())
            if total <= 0:
                selected = [a[0] for a in sorted_assets[: max(1, min(self.top_k, len(sorted_assets)))]]
                weights = {c: (1.0 / len(selected) if c in selected else 0.0) for c in cols}
            else:
                weights = {c: positive.get(c, 0.0) / total for c in cols}
        else:
            raise ValueError("weighting must be top_k, top_quantile, softmax, or score_weighted")

        if self.max_weight is not None:
            weights = _cap_and_renormalize(weights, self.max_weight)
        factor_scores = {}
        for name, factor_panel in panels.items():
            latest = factor_panel.scores.select(cols).row(-1)
            factor_scores[name] = {
                cols[idx]: float(latest[idx])
                for idx in range(len(cols))
                if np.isfinite(latest[idx])
            }
        self.last_selection_diagnostics = _selection_diagnostics(
            symbols=cols,
            factor_scores=factor_scores,
            composite_scores=score_dict,
            weights=weights,
            selected={symbol for symbol, weight in weights.items() if weight > 1e-12},
            weighting=self.weighting,
        )
        return weights


def _cap_and_renormalize(weights: dict[str, float], max_weight: float) -> dict[str, float]:
    keys = list(weights)
    arr = np.array([max(float(weights[k]), 0.0) for k in keys], dtype=float)
    if arr.sum() <= 0:
        arr = np.ones(len(keys), dtype=float) / len(keys)
    else:
        arr = arr / arr.sum()
    cap = float(max_weight)
    if cap * len(arr) < 1.0 - 1e-12:
        raise ValueError("max_weight is infeasible for the number of assets")
    for _ in range(len(arr) * 2 + 2):
        over = arr > cap
        if not np.any(over):
            break
        excess = float(np.sum(arr[over] - cap))
        arr[over] = cap
        under = arr < cap - 1e-12
        if not np.any(under):
            break
        room = cap - arr[under]
        arr[under] += excess * room / room.sum()
    arr = arr / arr.sum()
    return {k: float(v) for k, v in zip(keys, arr)}


def _selection_diagnostics(
    *,
    symbols: list[str],
    factor_scores: dict[str, dict[str, float]],
    composite_scores: dict[str, float],
    weights: dict[str, float],
    selected: set[str],
    weighting: str,
) -> list[dict]:
    valid = {
        symbol: float(score)
        for symbol, score in composite_scores.items()
        if np.isfinite(score)
    }
    ranked = sorted(valid.items(), key=lambda item: item[1], reverse=True)
    ranks = {symbol: idx for idx, (symbol, _) in enumerate(ranked, 1)}
    rows = []
    for symbol in symbols:
        row = {
            "symbol": symbol,
            "composite_score": valid.get(symbol),
            "rank": ranks.get(symbol),
            "selected": symbol in selected,
            "model_weight": float(weights.get(symbol, 0.0)),
            "weighting": weighting,
        }
        for factor, scores in factor_scores.items():
            row[f"{factor}_score"] = scores.get(symbol)
        rows.append(row)
    return rows
