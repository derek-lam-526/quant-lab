"""Source-of-truth registry for risk simulation method discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RiskSupportMode = Literal["replay", "returns"]


@dataclass(frozen=True)
class RiskMethodDefinition:
    """Discoverable metadata for one risk simulation method."""

    name: str
    description: str
    supported_modes: tuple[RiskSupportMode, ...]
    key_params: tuple[str, ...] = ()
    example: dict[str, object] = field(default_factory=dict)


SUPPORTED_RISK_METHODS: dict[str, RiskMethodDefinition] = {
    "bootstrap": RiskMethodDefinition(
        name="bootstrap",
        description="IID bootstrap of historical returns.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "bootstrap", "sims": 1000, "seed": 42},
    ),
    "block_bootstrap": RiskMethodDefinition(
        name="block_bootstrap",
        description="Moving-block bootstrap that keeps short return sequences together.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "block_size", "seed"),
        example={"method": "block_bootstrap", "sims": 1000, "block_size": 20},
    ),
    "stationary_bootstrap": RiskMethodDefinition(
        name="stationary_bootstrap",
        description="Bootstrap with random block lengths; a robust default for path risk.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "block_size", "seed"),
        example={"method": "stationary_bootstrap", "sims": 1000, "block_size": 20},
    ),
    "permutation": RiskMethodDefinition(
        name="permutation",
        description="Random permutation of observed returns.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "permutation", "sims": 1000},
    ),
    "normal": RiskMethodDefinition(
        name="normal",
        description="Parametric normal return simulation.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "normal", "sims": 1000},
    ),
    "t": RiskMethodDefinition(
        name="t",
        description="Parametric Student-t return simulation with fatter tails.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "t", "sims": 1000},
    ),
    "gaussian_copula": RiskMethodDefinition(
        name="gaussian_copula",
        description="Asset-level empirical marginal simulation with Gaussian copula dependence.",
        supported_modes=("replay",),
        key_params=("sims", "seed"),
        example={"method": "gaussian_copula", "sims": 500},
    ),
    "t_copula": RiskMethodDefinition(
        name="t_copula",
        description="Asset-level empirical marginal simulation with t-copula dependence.",
        supported_modes=("replay",),
        key_params=("sims", "seed"),
        example={"method": "t_copula", "sims": 500},
    ),
    "garch": RiskMethodDefinition(
        name="garch",
        description="Volatility-clustered GARCH-style return simulation.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "garch", "sims": 500},
    ),
    "heston": RiskMethodDefinition(
        name="heston",
        description="Stochastic-volatility scenario simulation.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "heston", "sims": 500},
    ),
    "regime": RiskMethodDefinition(
        name="regime",
        description="Two-state regime-switching simulation calibrated from benchmark behavior.",
        supported_modes=("replay", "returns"),
        key_params=("sims", "seed"),
        example={"method": "regime", "sims": 500},
    ),
}


def risk_method_names() -> list[str]:
    """Return supported risk methods in display order."""

    return list(SUPPORTED_RISK_METHODS)
