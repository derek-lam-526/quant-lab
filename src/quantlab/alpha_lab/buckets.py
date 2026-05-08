"""Score-to-bucket construction for alpha research."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from quantlab.alpha_lab.schemas import BucketPolicyConfig


@dataclass(frozen=True)
class BucketConstituent:
    """One asset's bucket membership and target weight."""

    symbol: str
    rank: int | None
    score: float | None
    selected: bool
    side: str
    pre_policy_weight: float
    final_weight: float
    exclusion_reason: str = ""
    asset_class: str = ""


def build_bucket_constituents(
    scores: dict[str, float],
    policy: BucketPolicyConfig,
    *,
    asset_classes: dict[str, str] | None = None,
) -> list[BucketConstituent]:
    """Build ranked bucket rows from one cross-section of factor scores."""

    asset_classes = asset_classes or {}
    valid = {
        symbol: float(score)
        for symbol, score in scores.items()
        if score is not None and np.isfinite(float(score))
    }
    ranked = sorted(valid.items(), key=lambda item: (-item[1], item[0]))
    ranks = {symbol: idx for idx, (symbol, _) in enumerate(ranked, 1)}
    if len(ranked) < policy.min_assets:
        return [
            BucketConstituent(
                symbol=symbol,
                rank=ranks.get(symbol),
                score=valid.get(symbol),
                selected=False,
                side="none",
                pre_policy_weight=0.0,
                final_weight=0.0,
                exclusion_reason="insufficient_valid_scores",
                asset_class=asset_classes.get(symbol, ""),
            )
            for symbol in scores
        ]

    weights = _raw_weights(ranked, policy, asset_classes)
    final_weights = _apply_caps(weights, policy, asset_classes)
    rows = []
    for symbol in scores:
        weight = float(final_weights.get(symbol, 0.0))
        selected = abs(weight) > 1e-12
        side = "long" if weight > 0 else "short" if weight < 0 else "none"
        rows.append(
            BucketConstituent(
                symbol=symbol,
                rank=ranks.get(symbol),
                score=valid.get(symbol),
                selected=selected,
                side=side,
                pre_policy_weight=float(weights.get(symbol, 0.0)),
                final_weight=weight,
                exclusion_reason=""
                if selected
                else ("missing_score" if symbol not in valid else "below_cutoff"),
                asset_class=asset_classes.get(symbol, ""),
            )
        )
    return sorted(rows, key=lambda row: (row.rank is None, row.rank or 10**9, row.symbol))


def _raw_weights(
    ranked: list[tuple[str, float]],
    policy: BucketPolicyConfig,
    asset_classes: dict[str, str],
) -> dict[str, float]:
    symbols = [symbol for symbol, _ in ranked]
    method = "long_only_top_k" if policy.method == "top_k" else policy.method
    if method == "long_only_top_k":
        selected = symbols[: min(policy.top_k, len(symbols))]
        return _equal(selected, 1.0)
    if method == "top_quantile":
        k = max(policy.min_assets, math.ceil(len(symbols) * policy.top_quantile))
        selected = symbols[: min(k, len(symbols))]
        return _equal(selected, 1.0)
    if method == "score_weighted":
        positives = {symbol: max(score, 0.0) for symbol, score in ranked}
        total = sum(positives.values())
        if total <= 0:
            return _equal(symbols[: min(policy.top_k, len(symbols))], 1.0)
        return {symbol: value / total for symbol, value in positives.items()}
    if method == "softmax":
        values = np.array([score for _, score in ranked], dtype=float)
        exp_scores = np.exp(values - np.max(values))
        weights = exp_scores / exp_scores.sum()
        return {symbol: float(weight) for (symbol, _), weight in zip(ranked, weights)}
    if method == "long_short_quantiles":
        k = max(1, math.ceil(len(symbols) * policy.top_quantile))
        longs = symbols[:k]
        shorts = symbols[-k:]
        return {**_equal(longs, 0.5), **_equal(shorts, -0.5)}
    if method == "sector_neutral_top_k":
        by_class: dict[str, list[str]] = {}
        for symbol in symbols:
            by_class.setdefault(asset_classes.get(symbol, "unknown"), []).append(symbol)
        selected = []
        per_class = max(1, math.ceil(policy.top_k / max(1, len(by_class))))
        for members in by_class.values():
            selected.extend(members[:per_class])
        return _equal(selected[: policy.top_k], 1.0)
    raise ValueError(f"Unknown bucket method: {policy.method}")


def _equal(symbols: list[str], gross: float) -> dict[str, float]:
    if not symbols:
        return {}
    return {symbol: gross / len(symbols) for symbol in symbols}


def _apply_caps(
    weights: dict[str, float],
    policy: BucketPolicyConfig,
    asset_classes: dict[str, str],
) -> dict[str, float]:
    if not weights:
        return weights
    out = dict(weights)
    if policy.max_weight is not None:
        cap = abs(float(policy.max_weight))
        out = {symbol: float(np.clip(weight, -cap, cap)) for symbol, weight in out.items()}
    for asset_class, cap in policy.asset_class_caps.items():
        members = [symbol for symbol in out if asset_classes.get(symbol, "") == str(asset_class)]
        total = sum(max(out[symbol], 0.0) for symbol in members)
        cap_f = max(0.0, float(cap))
        if total > cap_f > 0:
            scale = cap_f / total
            for symbol in members:
                if out[symbol] > 0:
                    out[symbol] *= scale
    long_total = sum(weight for weight in out.values() if weight > 0)
    short_total = -sum(weight for weight in out.values() if weight < 0)
    if short_total > 0:
        for symbol, weight in list(out.items()):
            if weight > 0 and long_total > 0:
                out[symbol] = weight / long_total * 0.5
            elif weight < 0 and short_total > 0:
                out[symbol] = weight / short_total * 0.5
        return out
    if long_total > 0:
        return {symbol: weight / long_total for symbol, weight in out.items()}
    return out
