from __future__ import annotations

import warnings

import polars as pl

from quantlab.portfolio_lab.models.min_variance import MinVarianceModel


def test_min_variance_falls_back_without_runtime_warnings_on_short_history() -> None:
    prices = pl.DataFrame({
        "timestamp": [1],
        "SPY": [100.0],
        "QQQ": [100.0],
        "BND": [100.0],
    })

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        weights = MinVarianceModel(lookback=120).fit(prices)

    assert caught == []
    assert weights == {"SPY": 1 / 3, "QQQ": 1 / 3, "BND": 1 / 3}


def test_min_variance_repairs_degenerate_covariance() -> None:
    prices = pl.DataFrame({
        "timestamp": [1, 2, 3, 4],
        "SPY": [100.0, 101.0, 102.0, 103.0],
        "QQQ": [100.0, 101.0, 102.0, 103.0],
        "BND": [100.0, 100.5, 101.0, 101.5],
    })

    weights = MinVarianceModel(lookback=120).fit(prices)

    assert set(weights) == {"SPY", "QQQ", "BND"}
    assert abs(sum(weights.values()) - 1.0) < 1e-8
    assert all(weight >= 0 for weight in weights.values())
