from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester, _rebalance_mask
from quantlab.portfolio_lab.experiments import PortfolioExperimentCandidate, run_walk_forward_sweep
from quantlab.portfolio_lab.models.base import AllocationModel
from quantlab.portfolio_lab.models.equal_weight import EqualWeightModel
from quantlab.portfolio_lab.policy import PortfolioPolicy


class StaticWeightsModel(AllocationModel):
    def __init__(self, weights: dict[str, float]) -> None:
        self.weights = weights

    @property
    def name(self) -> str:
        return "static_weights"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        return dict(self.weights)


def _prices(values: list[float] | None = None, n: int | None = None) -> pl.DataFrame:
    values = values or [100.0 + i for i in range(n or 80)]
    ts = [datetime(2020, 1, 2) + timedelta(days=i) for i in range(len(values))]
    return pl.DataFrame({
        "timestamp": ts,
        "SPY": values,
        "BND": [100.0] * len(values),
    })


def test_partial_weights_leave_cash_uninvested() -> None:
    prices = _prices([100.0, 110.0])
    cfg = BacktestConfig(
        name="cash",
        symbols=["SPY"],
        start_date="2020-01-02",
        rebalance_frequency="annual",
        slippage_bps=0.0,
        benchmark="SPY",
    )

    result = PortfolioBacktester(prices).run(cfg, StaticWeightsModel({"SPY": 0.70}))

    assert result.equity_curve["portfolio_value"][-1] == pytest.approx(107_000.0)
    assert result.metrics["cash_drag_pct"] == pytest.approx(29.02)


def test_leverage_is_preserved_only_when_enabled() -> None:
    prices = _prices([100.0, 100.0])
    levered = BacktestConfig(
        name="levered",
        symbols=["SPY"],
        start_date="2020-01-02",
        rebalance_frequency="annual",
        slippage_bps=0.0,
        benchmark="SPY",
        allow_leverage=True,
        max_gross_exposure=1.5,
    )
    unlevered = BacktestConfig(
        name="unlevered",
        symbols=["SPY"],
        start_date="2020-01-02",
        rebalance_frequency="annual",
        slippage_bps=0.0,
        benchmark="SPY",
    )

    levered_result = PortfolioBacktester(prices).run(levered, StaticWeightsModel({"SPY": 1.40}))
    unlevered_result = PortfolioBacktester(prices).run(unlevered, StaticWeightsModel({"SPY": 1.40}))

    assert levered_result.weight_history["weight"][0] == pytest.approx(1.40)
    assert unlevered_result.weight_history["weight"][0] == pytest.approx(1.00)


def test_policy_applies_symbol_caps_without_forcing_full_investment() -> None:
    policy = PortfolioPolicy(symbols=["SPY", "BND"], max_weights={"SPY": 0.50})

    weights, notes = policy.apply({"SPY": 0.90, "BND": 0.10})

    assert weights["SPY"] == pytest.approx(0.50)
    assert sum(weights.values()) == pytest.approx(0.60)
    assert "symbol_max_weights_applied" in notes


def test_rebalance_mask_supports_period_end_rebalancing() -> None:
    dates = pl.Series([
        datetime(2020, 1, 30).date(),
        datetime(2020, 1, 31).date(),
        datetime(2020, 2, 3).date(),
    ])

    first = _rebalance_mask(dates, "monthly", "first").to_list()
    last = _rebalance_mask(dates, "monthly", "last").to_list()

    assert first == [True, False, True]
    assert last == [False, True, True]


def test_execution_lag_delays_initial_rebalance() -> None:
    prices = _prices([100.0, 200.0])
    cfg = BacktestConfig(
        name="lag",
        symbols=["SPY"],
        start_date="2020-01-02",
        rebalance_frequency="annual",
        slippage_bps=0.0,
        benchmark="SPY",
        execution_lag_bars=1,
    )

    result = PortfolioBacktester(prices).run(cfg, StaticWeightsModel({"SPY": 1.0}))

    assert result.equity_curve["portfolio_value"][0] == pytest.approx(100_000.0)
    assert result.equity_curve["portfolio_value"][1] == pytest.approx(100_000.0)
    assert result.rebalance_history["reason"][0] == "scheduled_rebalance_lag_1"


def test_walk_forward_sweep_saves_ranked_artifacts(tmp_path: Path) -> None:
    prices = _prices(n=90)
    cfg = BacktestConfig(
        name="sweep",
        symbols=["SPY", "BND"],
        start_date="2020-01-02",
        benchmark="SPY",
        slippage_bps=0.0,
    )
    candidates = [
        PortfolioExperimentCandidate(
            name="equal",
            model_factory=EqualWeightModel,
            lookback=20,
            rebalance_frequency="monthly",
            slippage_bps=0.0,
        )
    ]

    result = run_walk_forward_sweep(
        prices,
        base_config=cfg,
        candidates=candidates,
        train_window=40,
        test_window=25,
        output_dir=tmp_path,
    )

    assert (result.path / "folds.parquet").exists()
    assert (result.path / "summary.parquet").exists()
    assert result.summary["rank"].to_list() == [1]
