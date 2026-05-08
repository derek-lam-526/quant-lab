"""Discoverable alpha configuration options derived from source registries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, get_args

from quantlab.alpha_lab.schemas import BucketPolicyConfig
from quantlab.factor_lab.registry import FACTOR_REGISTRY
from quantlab.risk_lab.registry import SUPPORTED_RISK_METHODS

REBALANCE_FREQUENCIES = ("daily", "weekly", "monthly", "quarterly", "annual")
REBALANCE_DAYS = ("first", "last")
ZSCORE_METHODS = ("standard", "rank")
DATA_LAYERS = ("bronze", "silver")
RISK_MODES = ("auto", "replay", "returns")


@dataclass(frozen=True)
class OptionRecord:
    """One user-facing config option."""

    name: str
    description: str
    category: str
    best_for: str = ""
    key_params: tuple[str, ...] = ()
    example: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["key_params"] = list(self.key_params)
        return payload


BUCKET_METHOD_DETAILS = {
    "long_only_top_k": (
        "Select the top-ranked assets and equal weight them.",
        "Simple long-only rotation with stable position sizes.",
    ),
    "top_k": (
        "Alias for long-only top-k selection.",
        "Compatibility with older configs.",
    ),
    "top_quantile": (
        "Hold the top fraction of the universe and equal weight selected assets.",
        "Universes where the right number of holdings should scale with size.",
    ),
    "score_weighted": (
        "Weight assets by positive composite score.",
        "Letting stronger signals receive larger allocations without full softmax.",
    ),
    "softmax": (
        "Convert scores into smooth positive weights with a softmax transform.",
        "Broad long-only portfolios where every valid score can receive some weight.",
    ),
    "long_short_quantiles": (
        "Long the top quantile and short the bottom quantile.",
        "Market-neutral or relative-value research.",
    ),
    "sector_neutral_top_k": (
        "Select top-ranked assets within asset-class buckets before final top-k.",
        "Reducing concentration when universe metadata has asset classes.",
    ),
}


def bucket_method_names() -> list[str]:
    """Return bucket methods from the Pydantic Literal annotation."""

    return list(get_args(BucketPolicyConfig.model_fields["method"].annotation))


def option_records(category: str = "all") -> list[OptionRecord]:
    """Return option records for one category or every supported category."""

    key = category.replace("_", "-").lower()
    records: list[OptionRecord] = []
    if key in {"all", "bucket-policy", "bucket"}:
        records.extend(_bucket_records())
    if key in {"all", "factors", "factor"}:
        records.extend(_factor_records())
    if key in {"all", "risk"}:
        records.extend(_risk_records())
    if key in {"all", "misc", "modes"}:
        records.extend(_misc_records())
    if key not in {"all", "bucket-policy", "bucket", "factors", "factor", "risk", "misc", "modes"}:
        raise ValueError(
            "category must be all, bucket-policy, factors, risk, misc, or modes"
        )
    return records


def valid_choice_map() -> dict[str, list[str]]:
    """Return valid config choices used by validation and tests."""

    return {
        "bucket_policy.method": bucket_method_names(),
        "factors": list(FACTOR_REGISTRY),
        "risk.method": list(SUPPORTED_RISK_METHODS),
        "risk.mode": list(RISK_MODES),
        "preprocessing.zscore_method": list(ZSCORE_METHODS),
        "data_layer": list(DATA_LAYERS),
        "backtest.rebalance": list(REBALANCE_FREQUENCIES),
        "bucket_policy.rebalance_frequency": list(REBALANCE_FREQUENCIES),
        "backtest.rebalance_day": list(REBALANCE_DAYS),
    }


def _bucket_records() -> list[OptionRecord]:
    records = []
    for method in bucket_method_names():
        description, best_for = BUCKET_METHOD_DETAILS.get(
            method,
            ("Bucket method registered in schema.", ""),
        )
        records.append(
            OptionRecord(
                name=method,
                category="bucket-policy",
                description=description,
                best_for=best_for,
                key_params=("top_k", "top_quantile", "min_assets", "max_weight"),
                example={"bucket_policy": {"method": method}},
            )
        )
    return records


def _factor_records() -> list[OptionRecord]:
    records = []
    for definition in FACTOR_REGISTRY.values():
        records.append(
            OptionRecord(
                name=definition.name,
                category="factors",
                description=definition.description,
                best_for=(
                    "Requires benchmark data."
                    if definition.requires_benchmark
                    else f"{definition.direction.title()} values rank better."
                ),
                key_params=tuple(definition.example_grid),
                example={
                    "factors": [definition.name],
                    "factor_grid": {definition.name: definition.example_grid},
                },
            )
        )
    return records


def _risk_records() -> list[OptionRecord]:
    records = []
    for definition in SUPPORTED_RISK_METHODS.values():
        records.append(
            OptionRecord(
                name=definition.name,
                category="risk",
                description=definition.description,
                best_for=f"Modes: {', '.join(definition.supported_modes)}",
                key_params=definition.key_params,
                example={"risk": {"enabled": True, **definition.example}},
            )
        )
    return records


def _misc_records() -> list[OptionRecord]:
    groups = {
        "rebalance_frequency": REBALANCE_FREQUENCIES,
        "rebalance_day": REBALANCE_DAYS,
        "zscore_method": ZSCORE_METHODS,
        "data_layer": DATA_LAYERS,
        "risk_mode": RISK_MODES,
    }
    return [
        OptionRecord(
            name=name,
            category="misc",
            description=f"Valid values: {', '.join(values)}",
            example={name: list(values)},
        )
        for name, values in groups.items()
    ]
