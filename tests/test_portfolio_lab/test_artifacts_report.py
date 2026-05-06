from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.models.equal_weight import EqualWeightModel
from quantlab.portfolio_lab.pipeline import ConstraintFilter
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
    assert "Allocation and Turnover" in html
    assert "Contribution" in html
    assert "Model Diagnostics" in html
    assert not result.turnover_history.is_empty()
    assert not result.cost_history.is_empty()
