from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from quantlab.factor_lab.models import MultiFactorModel
from quantlab.factor_lab.optimizer import optimize_factor_weights
from quantlab.factor_lab.preprocessing import preprocess_factor_frame
from quantlab.factor_lab.research import (
    compute_forward_returns,
    evaluate_factor,
    run_factor_research,
)
from quantlab.factor_lab.schemas import FactorPanel, FactorSpec


def _timestamps(n: int) -> list[datetime]:
    start = datetime(2020, 1, 2)
    return [start + timedelta(days=i) for i in range(n)]


def _price_matrix(n: int = 220) -> pl.DataFrame:
    x = np.arange(n, dtype=float)
    return pl.DataFrame({
        "timestamp": _timestamps(n),
        "AAA": (100 * np.cumprod(1 + 0.0018 + np.sin(x / 17) * 0.0008)).tolist(),
        "BBB": (100 * np.cumprod(1 + 0.0008 + np.sin(x / 19) * 0.0004)).tolist(),
        "CCC": (100 * np.cumprod(1 - 0.0002 + np.sin(x / 23) * 0.0002)).tolist(),
        "SPY": (100 * np.cumprod(1 + 0.0009 + np.sin(x / 21) * 0.0005)).tolist(),
    })


def test_preprocessing_handles_winsorize_and_zero_cross_section_std():
    raw = pl.DataFrame({
        "timestamp": _timestamps(3),
        "AAA": [1.0, 5.0, 2.0],
        "BBB": [1.0, 5.0, 100.0],
        "CCC": [1.0, 5.0, 3.0],
    })

    scored = preprocess_factor_frame(raw, winsorize_pct=0.1)

    assert scored.select(["AAA", "BBB", "CCC"]).row(0) == pytest.approx((0.0, 0.0, 0.0))
    assert np.isfinite(scored.select(["AAA", "BBB", "CCC"]).to_numpy()).all()


def test_forward_returns_do_not_use_past_returns():
    prices = pl.DataFrame({
        "timestamp": _timestamps(5),
        "AAA": [100.0, 110.0, 121.0, 133.1, 146.41],
        "BBB": [100.0, 90.0, 81.0, 72.9, 65.61],
    })

    forward = compute_forward_returns(prices, [2]).horizons[2]

    assert forward["AAA"][0] == pytest.approx(0.21)
    assert forward["BBB"][0] == pytest.approx(-0.19)
    assert forward["AAA"][3] is None


def test_factor_evaluation_detects_predictive_scores():
    ts = _timestamps(6)
    scores = pl.DataFrame({
        "timestamp": ts,
        "AAA": [3.0] * 6,
        "BBB": [2.0] * 6,
        "CCC": [1.0] * 6,
    })
    forward = pl.DataFrame({
        "timestamp": ts,
        "AAA": [0.03] * 5 + [None],
        "BBB": [0.01] * 5 + [None],
        "CCC": [-0.01] * 5 + [None],
    })
    panel = FactorPanel(spec=FactorSpec(name="toy"), scores=scores)

    result = evaluate_factor(panel, forward, horizon=1, quantiles=3)

    assert result.metrics["mean_rank_ic"] > 0.99
    assert result.metrics["quantile_spread_return"] > 0
    assert result.metrics["hit_rate"] == pytest.approx(1.0)


def test_optimizer_returns_non_negative_weights_that_sum_to_one():
    prices = _price_matrix()
    research = run_factor_research(
        prices,
        [FactorSpec("momentum", lookback=21), FactorSpec("low_vol", lookback=21, direction="lower")],
        universe="synthetic",
        horizons=[5, 10],
        benchmark="SPY",
    )

    result = optimize_factor_weights(
        research.panels,
        prices,
        horizons=[5, 10],
        train_window=80,
        test_window=40,
    )

    assert sum(result.weights.values()) == pytest.approx(1.0)
    assert all(w >= 0 for w in result.weights.values())
    assert set(result.weights) == {"momentum", "low_vol"}
    assert result.diagnostics["fold_count"] >= 1


def test_multifactor_model_supports_score_weighting_and_caps():
    prices = _price_matrix()
    model = MultiFactorModel(
        factor_weights={"momentum": 1.0},
        top_k=2,
        lookback=21,
        weighting="score_weighted",
        max_weight=0.65,
    )

    weights = model.fit(prices)

    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(0.0 <= w <= 0.65 + 1e-9 for w in weights.values())
    assert set(weights) == {"AAA", "BBB", "CCC", "SPY"}
