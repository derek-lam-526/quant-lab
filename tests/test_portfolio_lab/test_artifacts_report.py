from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.models.equal_weight import EqualWeightModel
from quantlab.portfolio_lab.pipeline import ConstraintFilter, RegimeAwareModel
from quantlab.portfolio_lab.report import generate_portfolio_report
from quantlab.portfolio_lab.run_manager import save_run


def _price_matrix(n: int = 180) -> pl.DataFrame:
    start = datetime(2020, 1, 2)
    ts = [start + timedelta(days=i) for i in range(n)]
    x = np.arange(n, dtype=float)
    return pl.DataFrame({
        "timestamp": ts,
        "SPY": (100 + x * 0.20 + np.sin(x / 8) * 2).tolist(),
        "BND": (80 + x * 0.04 + np.cos(x / 11)).tolist(),
        "GLD": (120 + x * 0.10 + np.sin(x / 6) * 3).tolist(),
        "SGOV": (100 + x * 0.015).tolist(),
    })


def test_constraint_filter_respects_bounds():
    filt = ConstraintFilter(max_weight=0.45, min_weight=0.05)
    weights = filt.apply({"SPY": 0.90, "BND": 0.08, "GLD": 0.02})

    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(0.05 <= w <= 0.45 for w in weights.values())


def test_portfolio_backtest_saves_enriched_artifacts(tmp_path):
    prices = _price_matrix()
    cfg = BacktestConfig(
        name="Portfolio Artifact Test",
        symbols=["SPY", "BND", "GLD"],
        start_date="2020-01-02",
        rebalance_frequency="monthly",
        benchmark="SPY",
    )
    result = PortfolioBacktester(prices).run(cfg, EqualWeightModel())
    run_path = save_run(result, tmp_path / "portfolio_run")

    for name in [
        "turnover_history.parquet",
        "cost_history.parquet",
        "rolling_metrics.parquet",
        "contribution.parquet",
    ]:
        assert (run_path / name).exists(), name

    report = generate_portfolio_report(result, tmp_path / "portfolio.html")
    html = report.read_text()
    assert "Executive Summary" in html
    assert "Benchmark Comparison" in html
    assert "Allocation, Drift, and Turnover" in html
    assert "Return and Risk Attribution" in html
    assert "Allocation Drift" in html
    assert "Diversification" in html
    assert "Rebalancing Analysis" in html
    assert "Scenario Performance" in html
    assert "Model Diagnostics" in html
    assert "effective_holdings" in result.metrics
    assert "information_ratio" in result.metrics
    assert not result.turnover_history.is_empty()
    assert not result.cost_history.is_empty()


def test_benchmark_can_be_outside_tradable_universe():
    prices = _price_matrix()
    cfg = BacktestConfig(
        name="External Benchmark Test",
        symbols=["SPY", "BND", "GLD"],
        start_date="2020-01-02",
        rebalance_frequency="monthly",
        benchmark="SGOV",
    )

    result = PortfolioBacktester(prices).run(cfg, EqualWeightModel())

    expected_benchmark = prices["SGOV"].to_numpy() / prices["SGOV"][0] * cfg.initial_capital
    np.testing.assert_allclose(
        result.equity_curve["benchmark_value"].to_numpy(),
        expected_benchmark,
    )
    assert "SGOV" not in result.weight_history["symbol"].unique().to_list()
    assert result.metrics["benchmark"]["label"] == "SGOV (benchmark)"


def test_external_benchmark_is_available_to_regime_detector_only():
    class RecordingDetector:
        def __init__(self) -> None:
            self.seen_columns: list[str] = []

        def get_regime(self, prices: pl.DataFrame) -> str:
            self.seen_columns = prices.columns
            return "normal"

    prices = _price_matrix()
    detector = RecordingDetector()
    model = RegimeAwareModel(
        regime_models={"normal": EqualWeightModel()},
        regime_detector=detector,
        default_model="normal",
    )
    cfg = BacktestConfig(
        name="Regime External Benchmark Test",
        symbols=["SPY", "BND", "GLD"],
        start_date="2020-01-02",
        rebalance_frequency="monthly",
        benchmark="SGOV",
    )

    result = PortfolioBacktester(prices).run(cfg, model)

    assert "SGOV" in detector.seen_columns
    assert "SGOV" not in result.weight_history["symbol"].unique().to_list()
