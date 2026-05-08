"""Template for adding a custom cross-sectional factor.

QuantLab factors currently need two integration points:

1. Add a FactorDefinition to FACTOR_REGISTRY in:
       src/quantlab/factor_lab/registry.py
2. Add a computation branch in compute_raw_factor() in:
       src/quantlab/factor_lab/library.py

This template shows both pieces in one place so they can be copied into the
right files.
"""

from __future__ import annotations

import polars as pl

from quantlab.factor_lab.registry import FactorDefinition
from quantlab.factor_lab.schemas import FactorSpec
from quantlab.indicators import rate_of_change, rolling_volatility


CUSTOM_FACTOR_NAME = "custom_quality_momentum"


def make_custom_factor_spec(lookback: int = 252) -> FactorSpec:
    """Default spec factory for the registry."""

    return FactorSpec(
        name=CUSTOM_FACTOR_NAME,
        lookback=lookback,
        direction="higher",
        params={
            "momentum_lookback": lookback,
            "vol_lookback": 63,
        },
    )


CUSTOM_FACTOR_DEFINITION = FactorDefinition(
    name=CUSTOM_FACTOR_NAME,
    description="Trailing return adjusted by realized volatility; higher values rank better.",
    default_spec=make_custom_factor_spec,
    direction="higher",
    requires_benchmark=False,
    example_grid={
        "momentum_lookback": [63, 126, 252],
        "vol_lookback": [21, 63, 126],
    },
)


def compute_custom_quality_momentum_raw(
    prices: pl.DataFrame,
    spec: FactorSpec,
) -> pl.DataFrame:
    """Return an unstandardized wide factor panel with timestamp plus symbol columns."""

    cols = [column for column in prices.columns if column != "timestamp"]
    momentum_lookback = int(spec.params.get("momentum_lookback", spec.lookback))
    vol_lookback = int(spec.params.get("vol_lookback", 63))

    exprs = []
    for symbol in cols:
        momentum = rate_of_change(symbol, momentum_lookback)
        vol = rolling_volatility(symbol, window=vol_lookback, annualise=True)
        exprs.append((momentum / (vol + 1e-12)).alias(symbol))

    return prices.select(["timestamp"] + exprs)


# Registry snippet:
# FACTOR_REGISTRY[CUSTOM_FACTOR_NAME] = CUSTOM_FACTOR_DEFINITION
#
# compute_raw_factor() snippet:
# if name == CUSTOM_FACTOR_NAME:
#     return compute_custom_quality_momentum_raw(prices, spec)
