"""Factor return labels, evaluation, and research orchestration."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl
from scipy.stats import rankdata

from quantlab.factor_lab.library import combine_factor_panels, compute_factor_panels
from quantlab.factor_lab.preprocessing import price_columns
from quantlab.factor_lab.schemas import (
    FactorEvaluationResult,
    FactorPanel,
    FactorResearchResult,
    FactorSpec,
    ForwardReturnPanel,
)


def compute_forward_returns(prices: pl.DataFrame, horizons: list[int]) -> ForwardReturnPanel:
    """Compute forward simple returns without using future data as features."""

    cols = price_columns(prices)
    out = {}
    for horizon in horizons:
        frame = prices.select(
            ["timestamp"] + [((pl.col(c).shift(-horizon) / pl.col(c)) - 1).alias(c) for c in cols]
        )
        out[int(horizon)] = frame
    return ForwardReturnPanel(horizons=out, metadata={"horizons": horizons, "columns": cols})


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return np.nan
    xv = x[valid]
    yv = y[valid]
    if np.std(xv, ddof=1) <= 0 or np.std(yv, ddof=1) <= 0:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = np.cumprod(1 + np.nan_to_num(returns, nan=0.0))
    peak = np.maximum.accumulate(equity)
    dd = equity / np.where(peak > 0, peak, 1.0) - 1
    return float(np.min(dd))


def _safe_autocorr(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    if finite.sum() < 3:
        return 0.0
    clean = values[finite]
    corr = _safe_corr(clean[:-1], clean[1:]) if len(clean) > 2 else 0.0
    return float(corr) if np.isfinite(corr) else 0.0


def _quantile_memberships(
    order: np.ndarray,
    names: np.ndarray,
    quantiles: int,
) -> tuple[dict[str, int], list[np.ndarray]]:
    bucket_count = min(quantiles, len(order))
    split_buckets = np.array_split(order, bucket_count)
    buckets = [np.array([], dtype=int) for _ in range(quantiles)]
    membership: dict[str, int] = {}
    for split_idx, bucket_idx in enumerate(split_buckets):
        q_idx = (
            1
            if bucket_count == 1
            else round(1 + split_idx * (quantiles - 1) / (bucket_count - 1))
        )
        buckets[q_idx - 1] = bucket_idx
        for asset in names[bucket_idx]:
            membership[str(asset)] = q_idx
    return membership, buckets


def evaluate_factor(
    panel: FactorPanel,
    forward_returns: pl.DataFrame,
    *,
    horizon: int,
    quantiles: int = 5,
    min_assets: int = 3,
    cost_bps: float = 0.0,
) -> FactorEvaluationResult:
    """Evaluate one factor against one forward return horizon."""

    if quantiles < 2:
        raise ValueError("quantiles must be at least 2")

    score_df = panel.scores
    cols = [c for c in price_columns(score_df) if c in forward_returns.columns]
    scores = score_df.select(cols).to_numpy().astype(float)
    returns = forward_returns.select(cols).to_numpy().astype(float)
    timestamps = score_df["timestamp"].to_list()

    ic_rows = []
    spread_rows = []
    top_sets: list[set[str]] = []
    valid_memberships: list[dict[str, int]] = []
    score_autocorrs = []
    total_valid = 0
    total_possible = len(scores) * len(cols) if cols else 0
    cost_rate = float(cost_bps) / 10_000.0

    for idx, ts in enumerate(timestamps):
        x = scores[idx]
        y = returns[idx]
        valid = np.isfinite(x) & np.isfinite(y)
        total_valid += int(valid.sum())
        if valid.sum() < min_assets:
            continue
        xv = x[valid]
        yv = y[valid]
        names = np.array(cols)[valid]
        pearson = _safe_corr(xv, yv)
        spearman = _safe_corr(rankdata(xv, method="average"), rankdata(yv, method="average"))
        order = np.argsort(xv)
        membership, buckets = _quantile_memberships(order, names, quantiles)
        high_idx = buckets[-1]
        quantile_values = {
            f"q{q_idx}_return": float(np.nanmean(yv[bucket_idx])) if len(bucket_idx) else np.nan
            for q_idx, bucket_idx in enumerate(buckets, 1)
        }
        spread = float(quantile_values[f"q{quantiles}_return"] - quantile_values["q1_return"])
        cur_top = set(names[high_idx].tolist())
        turnover = (
            1 - len(top_sets[-1] & cur_top) / max(len(cur_top), 1)
            if top_sets
            else np.nan
        )
        adjusted_spread = spread - (0.0 if np.isnan(turnover) else turnover * cost_rate)
        top_sets.append(set(names[high_idx].tolist()))
        valid_memberships.append(membership)
        if idx > 0:
            score_autocorrs.append(_safe_corr(scores[idx - 1], scores[idx]))
        ic_rows.append({"timestamp": ts, "ic": pearson, "rank_ic": spearman})
        spread_rows.append({
            "timestamp": ts,
            **quantile_values,
            "top_return": quantile_values[f"q{quantiles}_return"],
            "bottom_return": quantile_values["q1_return"],
            "spread_return": spread,
            "cost_adjusted_spread_return": adjusted_spread,
            "top_turnover": turnover,
        })

    ic_df = pl.DataFrame(ic_rows) if ic_rows else pl.DataFrame(
        schema={"timestamp": pl.Datetime, "ic": pl.Float64, "rank_ic": pl.Float64}
    )
    quantile_schema = {f"q{q}_return": pl.Float64 for q in range(1, quantiles + 1)}
    spread_df = pl.DataFrame(spread_rows) if spread_rows else pl.DataFrame(
        schema={
            "timestamp": pl.Datetime,
            **quantile_schema,
            "top_return": pl.Float64,
            "bottom_return": pl.Float64,
            "spread_return": pl.Float64,
            "cost_adjusted_spread_return": pl.Float64,
            "top_turnover": pl.Float64,
        }
    )

    ic = np.array(ic_df["ic"].to_list(), dtype=float) if not ic_df.is_empty() else np.array([])
    rank_ic = np.array(ic_df["rank_ic"].to_list(), dtype=float) if not ic_df.is_empty() else np.array([])
    spread = np.array(spread_df["spread_return"].to_list(), dtype=float) if not spread_df.is_empty() else np.array([])
    adjusted_spread = (
        np.array(spread_df["cost_adjusted_spread_return"].to_list(), dtype=float)
        if not spread_df.is_empty()
        else np.array([])
    )
    annualizer = math.sqrt(max(1.0, 252 / max(1, horizon)))
    rank_ic_std = np.nanstd(rank_ic, ddof=1) if np.isfinite(rank_ic).sum() > 1 else np.nan
    spread_std = np.nanstd(spread, ddof=1) if np.isfinite(spread).sum() > 1 else np.nan
    adjusted_spread_std = (
        np.nanstd(adjusted_spread, ddof=1) if np.isfinite(adjusted_spread).sum() > 1 else np.nan
    )
    turnover = np.array(
        spread_df["top_turnover"].to_list(),
        dtype=float,
    ) if not spread_df.is_empty() else np.array([])
    transition_counts = np.zeros((quantiles, quantiles), dtype=float)
    for prev, cur in zip(valid_memberships, valid_memberships[1:]):
        for asset, prev_q in prev.items():
            cur_q = cur.get(asset)
            if cur_q is not None:
                transition_counts[prev_q - 1, cur_q - 1] += 1
    transition_rows = []
    row_sums = transition_counts.sum(axis=1)
    for from_q in range(1, quantiles + 1):
        for to_q in range(1, quantiles + 1):
            denom = row_sums[from_q - 1]
            transition_rows.append({
                "from_quantile": from_q,
                "to_quantile": to_q,
                "probability": float(transition_counts[from_q - 1, to_q - 1] / denom) if denom > 0 else 0.0,
                "count": float(transition_counts[from_q - 1, to_q - 1]),
            })
    transition_df = pl.DataFrame(transition_rows)

    metrics = {
        "mean_ic": float(np.nanmean(ic)) if np.isfinite(ic).any() else 0.0,
        "mean_rank_ic": float(np.nanmean(rank_ic)) if np.isfinite(rank_ic).any() else 0.0,
        "icir": float(np.nanmean(rank_ic) / rank_ic_std * annualizer) if rank_ic_std and rank_ic_std > 0 else 0.0,
        "ic_autocorr": _safe_autocorr(ic),
        "rank_ic_autocorr": _safe_autocorr(rank_ic),
        "score_autocorr": float(np.nanmean(score_autocorrs)) if np.isfinite(score_autocorrs).any() else 0.0,
        "quantile_spread_return": float(np.nanmean(spread)) if np.isfinite(spread).any() else 0.0,
        "cost_adjusted_spread_return": float(np.nanmean(adjusted_spread)) if np.isfinite(adjusted_spread).any() else 0.0,
        "spread_sharpe": float(np.nanmean(spread) / spread_std * annualizer) if spread_std and spread_std > 0 else 0.0,
        "cost_adjusted_spread_sharpe": (
            float(np.nanmean(adjusted_spread) / adjusted_spread_std * annualizer)
            if adjusted_spread_std and adjusted_spread_std > 0
            else 0.0
        ),
        "hit_rate": float(np.nanmean(spread > 0)) if len(spread) else 0.0,
        "turnover": float(np.nanmean(turnover)) if np.isfinite(turnover).any() else 0.0,
        "max_drawdown": _max_drawdown(spread),
        "coverage": float(total_valid / total_possible) if total_possible else 0.0,
        "observations": float(len(spread)),
    }
    return FactorEvaluationResult(
        factor_name=panel.spec.name,
        horizon=horizon,
        metrics=metrics,
        ic_history=ic_df,
        quantile_returns=spread_df,
        quantile_transition=transition_df,
        metadata={"columns": cols, "quantiles": quantiles, "cost_bps": cost_bps},
    )


def factor_correlation_matrix(panels: dict[str, FactorPanel]) -> pl.DataFrame:
    """Compute average cross-sectional score correlation between factors."""

    names = list(panels)
    rows = []
    for left in names:
        row = {"factor": left}
        left_df = panels[left].scores
        cols = price_columns(left_df)
        left_arr = left_df.select(cols).to_numpy().astype(float).ravel()
        for right in names:
            right_arr = panels[right].scores.select(cols).to_numpy().astype(float).ravel()
            row[right] = _safe_corr(left_arr, right_arr)
        rows.append(row)
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def evaluate_panels(
    panels: dict[str, FactorPanel],
    forward_panel: ForwardReturnPanel,
    *,
    quantiles: int = 5,
    cost_bps: float = 0.0,
) -> list[FactorEvaluationResult]:
    """Evaluate every factor panel across every requested horizon."""

    results = []
    for panel in panels.values():
        for horizon, returns in forward_panel.horizons.items():
            results.append(evaluate_factor(
                panel,
                returns,
                horizon=horizon,
                quantiles=quantiles,
                cost_bps=cost_bps,
            ))
    return results


def run_factor_research(
    prices: pl.DataFrame,
    specs: list[FactorSpec],
    *,
    universe: str,
    horizons: list[int],
    benchmark: str | None = None,
    quantiles: int = 5,
    cost_bps: float = 0.0,
) -> FactorResearchResult:
    """Run a complete factor research pass."""

    panels = compute_factor_panels(prices, specs, benchmark=benchmark)
    forward = compute_forward_returns(prices, horizons)
    evaluations = evaluate_panels(panels, forward, quantiles=quantiles, cost_bps=cost_bps)
    run_id = f"{datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}_{universe}_factor_research"
    return FactorResearchResult(
        run_id=run_id,
        universe=universe,
        panels=panels,
        forward_returns=forward,
        evaluations=evaluations,
        factor_correlation=factor_correlation_matrix(panels),
    )


def evaluate_composite(
    panels: dict[str, FactorPanel],
    weights: dict[str, float],
    forward_panel: ForwardReturnPanel,
    *,
    horizon: int,
    quantiles: int = 5,
    cost_bps: float = 0.0,
) -> FactorEvaluationResult:
    """Evaluate a weighted composite as a synthetic factor."""

    composite = combine_factor_panels(panels, weights)
    spec = FactorSpec(name="composite", params={"weights": weights})
    panel = FactorPanel(spec=spec, scores=composite, metadata={"weights": weights})
    return evaluate_factor(
        panel,
        forward_panel.horizons[horizon],
        horizon=horizon,
        quantiles=quantiles,
        cost_bps=cost_bps,
    )
