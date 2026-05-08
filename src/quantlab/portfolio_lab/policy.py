"""Portfolio construction policy and target-weight constraints."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PortfolioPolicy:
    """Post-process model weights before execution.

    Allocation models express desired exposure. The policy layer expresses
    portfolio-management constraints such as caps, cash bounds, and turnover
    throttles without baking those rules into every model.
    """

    symbols: list[str]
    allow_leverage: bool = False
    max_gross_exposure: float = 1.0
    min_cash: float = 0.0
    max_cash: float = 1.0
    max_turnover: float | None = None
    min_weights: dict[str, float] = field(default_factory=dict)
    max_weights: dict[str, float] = field(default_factory=dict)
    asset_classes: dict[str, str] = field(default_factory=dict)
    asset_class_caps: dict[str, float] = field(default_factory=dict)

    def apply(
        self,
        weights: dict[str, float],
        *,
        current_weights: dict[str, float] | None = None,
    ) -> tuple[dict[str, float], list[str]]:
        """Return constrained long-only weights and policy notes."""

        notes: list[str] = []
        target = {
            symbol: _finite_float(weights.get(symbol, 0.0))
            for symbol in self.symbols
        }

        negatives = [symbol for symbol, weight in target.items() if weight < 0]
        if negatives:
            notes.append("short_weights_clipped")
            target = {symbol: max(weight, 0.0) for symbol, weight in target.items()}

        target = self._apply_symbol_floors(target, notes)
        target = self._apply_symbol_caps(target, notes)
        target = self._apply_asset_class_caps(target, notes)
        target = self._apply_exposure_bounds(target, notes)
        target = self._apply_cash_bounds(target, notes)
        target = self._apply_turnover_cap(target, current_weights or {}, notes)
        target = self._apply_symbol_caps(target, notes)
        target = self._apply_asset_class_caps(target, notes)
        target = self._apply_exposure_bounds(target, notes)
        return target, notes

    def _apply_symbol_floors(self, weights: dict[str, float], notes: list[str]) -> dict[str, float]:
        out = dict(weights)
        changed = False
        for symbol, weight in list(out.items()):
            floor = max(0.0, _finite_float(self.min_weights.get(symbol, 0.0)))
            if floor > 0 and 0 < weight < floor:
                out[symbol] = floor
                changed = True
        if changed:
            notes.append("symbol_min_weights_applied")
        return out

    def _apply_symbol_caps(self, weights: dict[str, float], notes: list[str]) -> dict[str, float]:
        out = dict(weights)
        changed = False
        for symbol, weight in list(out.items()):
            cap = self.max_weights.get(symbol)
            if cap is not None and weight > float(cap):
                out[symbol] = max(0.0, float(cap))
                changed = True
        if changed:
            notes.append("symbol_max_weights_applied")
        return out

    def _apply_asset_class_caps(
        self,
        weights: dict[str, float],
        notes: list[str],
    ) -> dict[str, float]:
        if not self.asset_classes or not self.asset_class_caps:
            return weights
        out = dict(weights)
        changed = False
        for asset_class, cap in self.asset_class_caps.items():
            members = [
                symbol
                for symbol in self.symbols
                if str(self.asset_classes.get(symbol, "")) == str(asset_class)
            ]
            total = sum(out.get(symbol, 0.0) for symbol in members)
            cap_f = max(0.0, float(cap))
            if members and total > cap_f and total > 0:
                scale = cap_f / total
                for symbol in members:
                    out[symbol] = out.get(symbol, 0.0) * scale
                changed = True
        if changed:
            notes.append("asset_class_caps_applied")
        return out

    def _apply_exposure_bounds(
        self,
        weights: dict[str, float],
        notes: list[str],
    ) -> dict[str, float]:
        gross = sum(abs(weight) for weight in weights.values())
        limit = float(
            self.max_gross_exposure
            if self.allow_leverage
            else min(1.0, self.max_gross_exposure)
        )
        if gross > limit > 0:
            scale = limit / gross
            notes.append("gross_exposure_scaled")
            return {symbol: weight * scale for symbol, weight in weights.items()}
        if gross > 1.0 and not self.allow_leverage:
            notes.append("leverage_removed")
            return {symbol: weight / gross for symbol, weight in weights.items()}
        return weights

    def _apply_cash_bounds(self, weights: dict[str, float], notes: list[str]) -> dict[str, float]:
        invested = sum(weights.values())
        if invested <= 0:
            return weights
        max_invested = (
            self.max_gross_exposure
            if self.allow_leverage
            else min(1.0, max(0.0, 1.0 - self.min_cash))
        )
        if invested > max_invested > 0:
            notes.append("min_cash_applied")
            return {symbol: weight * max_invested / invested for symbol, weight in weights.items()}

        min_invested = max(0.0, 1.0 - self.max_cash)
        if not self.allow_leverage and invested < min_invested:
            notes.append("max_cash_applied")
            return {symbol: weight * min_invested / invested for symbol, weight in weights.items()}
        return weights

    def _apply_turnover_cap(
        self,
        weights: dict[str, float],
        current_weights: dict[str, float],
        notes: list[str],
    ) -> dict[str, float]:
        if self.max_turnover is None:
            return weights
        turnover = sum(
            abs(weights.get(symbol, 0.0) - current_weights.get(symbol, 0.0))
            for symbol in self.symbols
        )
        cap = max(0.0, float(self.max_turnover))
        if turnover <= cap or turnover <= 1e-12:
            return weights
        scale = cap / turnover
        notes.append("turnover_cap_applied")
        return {
            symbol: current_weights.get(symbol, 0.0)
            + (weights.get(symbol, 0.0) - current_weights.get(symbol, 0.0)) * scale
            for symbol in self.symbols
        }


def _finite_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    return out if np.isfinite(out) else 0.0
