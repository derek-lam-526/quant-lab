"""Factor candidate expansion for alpha experiments."""

from __future__ import annotations

from itertools import product
from typing import Any

from quantlab.factor_lab.registry import get_factor_definition
from quantlab.factor_lab.schemas import FactorSpec


def expand_factor_specs(
    factors: list[str],
    factor_grid: dict[str, dict[str, Any]] | None = None,
    *,
    preprocessing: dict[str, Any] | None = None,
    default_lookback: int = 252,
) -> list[FactorSpec]:
    """Expand factor names and parameter grids into uniquely named specs."""

    factor_grid = factor_grid or {}
    preprocessing = preprocessing or {}
    specs: list[FactorSpec] = []
    for formula in factors:
        definition = get_factor_definition(formula)
        grid = factor_grid.get(formula, {})
        combos = _grid_product(grid)
        for combo in combos:
            lookback = _lookback_for(formula, combo, default_lookback)
            name = _spec_name(formula, combo)
            params = {k: v for k, v in combo.items() if k not in {"lookback", "direction"}}
            params["formula"] = formula
            params = {**definition.params, **params}
            specs.append(
                FactorSpec(
                    name=name,
                    lookback=lookback,
                    direction=str(
                        combo.get(
                            "direction",
                            definition.direction,
                        )
                    ),
                    transform=str(
                        combo.get("transform", preprocessing.get("transform", "identity"))
                    ),
                    winsorize_pct=float(preprocessing.get("winsorize_pct", 0.01)),
                    zscore_method=str(preprocessing.get("zscore_method", "standard")),
                    params=params,
                )
            )
    return specs


def factor_lineage(specs: list[FactorSpec]) -> list[dict[str, Any]]:
    """Return JSON-friendly factor lineage records."""

    rows = []
    for spec in specs:
        formula = str(spec.params.get("formula", spec.name))
        definition = get_factor_definition(formula)
        rows.append(
            {
                "name": spec.name,
                "formula": formula,
                "lookback": spec.lookback,
                "direction": spec.direction,
                "transform": spec.transform,
                "winsorize_pct": spec.winsorize_pct,
                "zscore_method": spec.zscore_method,
                "params": dict(spec.params),
                "requires_benchmark": definition.requires_benchmark,
                "required_history": max(spec.lookback, int(spec.params.get("fast", 1))),
            }
        )
    return rows


def _grid_product(grid: dict[str, Any]) -> list[dict[str, Any]]:
    if not grid:
        return [{}]
    keys = list(grid)
    values = [
        value if isinstance(value, list) else [value] for value in (grid[key] for key in keys)
    ]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def _lookback_for(formula: str, combo: dict[str, Any], default: int) -> int:
    if "lookback" in combo:
        return int(combo["lookback"])
    if formula == "trend" and "slow" in combo:
        return int(combo["slow"])
    return get_factor_definition(formula).make_spec(default).lookback


def _spec_name(formula: str, combo: dict[str, Any]) -> str:
    if not combo:
        return formula
    parts = [formula]
    for key in sorted(combo):
        if key in {"direction", "transform"}:
            continue
        short = {"lookback": "lb", "slow": "slow", "fast": "fast"}.get(key, key)
        value = str(combo[key]).replace(".", "p").replace("-", "m")
        parts.append(f"{short}{value}")
    return "_".join(parts)
