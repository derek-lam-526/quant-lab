"""Source-of-truth registry for user-facing factor discovery."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from quantlab.factor_lab.schemas import FactorSpec


@dataclass(frozen=True)
class FactorDefinition:
    """Discoverable metadata and default spec factory for one factor."""

    name: str
    description: str
    default_spec: Callable[[int], FactorSpec]
    direction: str = "higher"
    requires_benchmark: bool = False
    example_grid: dict[str, list[int | float | str]] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)

    def make_spec(self, lookback: int = 252) -> FactorSpec:
        """Return the default spec used by research commands."""

        return self.default_spec(lookback)


FACTOR_REGISTRY: dict[str, FactorDefinition] = {
    "momentum": FactorDefinition(
        name="momentum",
        description="Cross-sectional trailing return; higher recent winners rank higher.",
        default_spec=lambda lookback: FactorSpec(name="momentum", lookback=lookback),
        example_grid={"lookback": [63, 126, 252]},
    ),
    "low_vol": FactorDefinition(
        name="low_vol",
        description=(
            "Realized volatility; lower-volatility assets rank higher after direction flip."
        ),
        default_spec=lambda lookback: FactorSpec(
            name="low_vol",
            lookback=min(60, lookback),
            direction="lower",
        ),
        direction="lower",
        example_grid={"lookback": [21, 63, 126]},
    ),
    "trend": FactorDefinition(
        name="trend",
        description="Fast moving average versus slow moving average trend strength.",
        default_spec=lambda lookback: FactorSpec(
            name="trend",
            lookback=max(200, lookback),
            params={"fast": 50},
        ),
        example_grid={"fast": [20, 50], "slow": [100, 200]},
        params={"fast": 50},
    ),
    "short_reversal": FactorDefinition(
        name="short_reversal",
        description="Short-horizon reversal; lower recent return ranks higher.",
        default_spec=lambda lookback: FactorSpec(
            name="short_reversal",
            lookback=21,
            direction="lower",
        ),
        direction="lower",
        example_grid={"lookback": [5, 10, 21]},
    ),
    "downside_vol": FactorDefinition(
        name="downside_vol",
        description="Downside-only realized volatility; lower downside risk ranks higher.",
        default_spec=lambda lookback: FactorSpec(
            name="downside_vol",
            lookback=min(63, lookback),
            direction="lower",
        ),
        direction="lower",
        example_grid={"lookback": [21, 63, 126]},
    ),
    "drawdown_recovery": FactorDefinition(
        name="drawdown_recovery",
        description="Recovery from recent drawdown; stronger recovery ranks higher.",
        default_spec=lambda lookback: FactorSpec(
            name="drawdown_recovery",
            lookback=min(126, lookback),
        ),
        example_grid={"lookback": [63, 126, 252]},
    ),
    "relative_strength": FactorDefinition(
        name="relative_strength",
        description="Momentum relative to the benchmark; higher relative strength ranks higher.",
        default_spec=lambda lookback: FactorSpec(
            name="relative_strength",
            lookback=min(126, lookback),
        ),
        requires_benchmark=True,
        example_grid={"lookback": [63, 126, 252]},
    ),
    "beta": FactorDefinition(
        name="beta",
        description="Rolling benchmark beta; lower beta ranks higher.",
        default_spec=lambda lookback: FactorSpec(
            name="beta",
            lookback=min(126, lookback),
            direction="lower",
        ),
        direction="lower",
        requires_benchmark=True,
        example_grid={"lookback": [63, 126, 252]},
    ),
    "correlation": FactorDefinition(
        name="correlation",
        description="Rolling benchmark correlation; lower correlation ranks higher.",
        default_spec=lambda lookback: FactorSpec(
            name="correlation",
            lookback=min(126, lookback),
            direction="lower",
        ),
        direction="lower",
        requires_benchmark=True,
        example_grid={"lookback": [63, 126, 252]},
    ),
    "carry": FactorDefinition(
        name="carry",
        description="ETF carry proxy from positive drift minus realized volatility.",
        default_spec=lambda lookback: FactorSpec(name="carry", lookback=min(63, lookback)),
        example_grid={"lookback": [21, 63, 126]},
    ),
}


def factor_names() -> list[str]:
    """Return registered factor names in display order."""

    return list(FACTOR_REGISTRY)


def get_factor_definition(name: str) -> FactorDefinition:
    """Return a factor definition or raise a user-facing error."""

    try:
        return FACTOR_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown factor: {name}") from exc
