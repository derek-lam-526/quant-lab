from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from quantlab.factor_lab.alphalens_bridge import build_alphalens_factor_data
from quantlab.factor_lab.constituents import build_factor_constituents
from quantlab.factor_lab.models import MultiFactorModel
from quantlab.factor_lab.optimizer import optimize_factor_weights
from quantlab.factor_lab.preprocessing import preprocess_factor_frame
from quantlab.factor_lab.report import generate_factor_report
from quantlab.factor_lab.research import (
    compute_forward_returns,
    evaluate_factor,
    run_factor_research,
)
from quantlab.factor_lab.run_manager import save_factor_research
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


def test_factor_evaluation_tracks_full_quantiles_turnover_and_costs():
    ts = _timestamps(7)
    scores = pl.DataFrame({
        "timestamp": ts,
        "AAA": [3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0],
        "BBB": [2.0] * 7,
        "CCC": [1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0],
    })
    forward = pl.DataFrame({
        "timestamp": ts,
        "AAA": [0.03, -0.01, 0.03, -0.01, 0.03, -0.01, None],
        "BBB": [0.01] * 6 + [None],
        "CCC": [-0.01, 0.03, -0.01, 0.03, -0.01, 0.03, None],
    })
    panel = FactorPanel(spec=FactorSpec(name="toy"), scores=scores)

    result = evaluate_factor(panel, forward, horizon=1, quantiles=3, cost_bps=10)

    assert {"q1_return", "q2_return", "q3_return", "top_turnover"}.issubset(
        set(result.quantile_returns.columns)
    )
    assert result.quantile_transition.height == 9
    assert result.metrics["turnover"] > 0
    assert result.metrics["cost_adjusted_spread_return"] < result.metrics["quantile_spread_return"]


def test_alphalens_bridge_builds_clean_factor_data():
    prices = _price_matrix(80)
    research = run_factor_research(
        prices,
        [FactorSpec("momentum", lookback=10)],
        universe="synthetic",
        horizons=[1, 5],
        quantiles=3,
    )

    factor_data = build_alphalens_factor_data(
        research.panels["momentum"],
        research.forward_returns,
        quantiles=3,
    )

    assert list(factor_data.index.names) == ["date", "asset"]
    assert {"factor", "factor_quantile", "1D", "5D"}.issubset(factor_data.columns)
    assert factor_data["factor_quantile"].between(1, 3).all()


def test_factor_constituents_include_ranks_quantiles_and_forward_returns():
    prices = _price_matrix(80)
    research = run_factor_research(
        prices,
        [FactorSpec("momentum", lookback=10)],
        universe="synthetic",
        horizons=[1, 5],
        quantiles=3,
    )

    constituents = build_factor_constituents(
        research.panels["momentum"],
        research.forward_returns,
        quantiles=3,
    )

    assert {"timestamp", "factor", "asset", "score", "rank", "percentile", "quantile", "1D", "5D"}.issubset(
        constituents.columns
    )
    latest = constituents.filter(pl.col("timestamp") == constituents["timestamp"].max())
    assert latest.sort("rank")["rank"].to_list() == list(range(1, latest.height + 1))
    assert latest["quantile"].min() >= 1
    assert latest["quantile"].max() <= 3


def test_factor_run_persists_deep_analytics_and_notebook(tmp_path):
    prices = _price_matrix(90)
    research = run_factor_research(
        prices,
        [FactorSpec("momentum", lookback=10)],
        universe="synthetic",
        horizons=[1, 5],
        quantiles=3,
        cost_bps=5,
    )

    run_path = save_factor_research(research, run_dir=tmp_path)
    report_path = generate_factor_report(run_path)

    assert report_path.exists()
    assert (run_path / "factor_research.ipynb").exists()
    assert list((run_path / "alphalens").glob("*_factor_data.parquet"))
    assert list((run_path / "constituents").glob("*_constituents.parquet"))
    assert list((run_path / "evaluations").glob("*_transition.parquet"))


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
