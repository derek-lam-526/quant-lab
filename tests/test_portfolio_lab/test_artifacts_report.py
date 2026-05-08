from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quantlab.factor_lab.models import MultiFactorModel
from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.models.base import AllocationModel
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


def _wide_price_matrix(symbol_count: int = 30, n: int = 140) -> pl.DataFrame:
    start = datetime(2020, 1, 2)
    ts = [start + timedelta(days=i) for i in range(n)]
    x = np.arange(n, dtype=float)
    data = {"timestamp": ts}
    for idx in range(symbol_count):
        data[f"S{idx:02d}"] = (100 + x * (0.05 + idx * 0.001)).tolist()
    return pl.DataFrame(data)


class SparseDiagnosticsModel(AllocationModel):
    def __init__(self, symbols: list[str]) -> None:
        self.symbols = symbols
        self.calls = 0
        self.last_selection_diagnostics: list[dict] = []

    @property
    def name(self) -> str:
        return "sparse_diagnostics"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        self.calls += 1
        score = None if self.calls < 5 else 0.063285
        self.last_selection_diagnostics = [
            {
                "symbol": symbol,
                "selected": True,
                "rank": idx + 1,
                "composite_score": score,
                "custom_factor_score": score,
            }
            for idx, symbol in enumerate(self.symbols)
        ]
        return {symbol: 1.0 / len(self.symbols) for symbol in self.symbols}


def test_constraint_filter_respects_bounds() -> None:
    filt = ConstraintFilter(max_weight=0.45, min_weight=0.05)
    weights = filt.apply({"SPY": 0.90, "BND": 0.08, "GLD": 0.02})

    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(0.05 <= w <= 0.45 for w in weights.values())


def test_portfolio_backtest_saves_enriched_artifacts(tmp_path: Path) -> None:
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


def test_multifactor_model_exposes_selection_diagnostics_for_weighting_modes() -> None:
    prices = _price_matrix()
    for weighting in ["top_k", "top_quantile", "softmax", "score_weighted"]:
        model = MultiFactorModel(
            factors={"momentum": 1.0},
            top_k=2,
            lookback=21,
            weighting=weighting,
        )

        weights = model.fit(prices)
        diagnostics = model.last_selection_diagnostics

        assert sum(weights.values()) == pytest.approx(1.0)
        assert diagnostics
        assert {row["symbol"] for row in diagnostics} == {"SPY", "BND", "GLD", "SGOV"}
        assert {"composite_score", "rank", "selected", "model_weight"}.issubset(
            diagnostics[0]
        )


def test_multifactor_backtest_persists_selection_history_and_report(tmp_path: Path) -> None:
    prices = _price_matrix()
    cfg = BacktestConfig(
        name="Selection History Test",
        symbols=["SPY", "BND", "GLD", "SGOV"],
        start_date="2020-01-02",
        rebalance_frequency="monthly",
        benchmark="SPY",
        slippage_bps=0.0,
        allocation_lookback=30,
    )
    model = MultiFactorModel(
        factors={"momentum": 1.0},
        top_k=2,
        lookback=21,
        weighting="top_k",
    )

    result = PortfolioBacktester(prices).run(cfg, model)
    run_path = save_run(result, tmp_path / "portfolio_run")
    report = generate_portfolio_report(result, tmp_path / "selection_report.html")
    html = report.read_text()

    assert (run_path / "selection_history.parquet").exists()
    assert not result.selection_history.is_empty()
    assert "Selection Rationale" in html
    latest_ts = result.selection_history["timestamp"].max()
    latest_selection = result.selection_history.filter(pl.col("timestamp") == latest_ts)
    latest_weights = result.weight_history.filter(pl.col("timestamp") == latest_ts)
    joined = latest_selection.join(latest_weights, on=["timestamp", "symbol"])
    assert not joined.is_empty()
    diff = (joined["final_weight"] - joined["weight"]).abs().max()
    assert diff < 1e-9


def test_selection_history_handles_sparse_score_columns() -> None:
    prices = _wide_price_matrix()
    symbols = [col for col in prices.columns if col != "timestamp"]
    cfg = BacktestConfig(
        name="Sparse Selection History Test",
        symbols=symbols,
        start_date="2020-01-02",
        rebalance_frequency="monthly",
        benchmark=symbols[0],
        slippage_bps=0.0,
    )

    result = PortfolioBacktester(prices).run(cfg, SparseDiagnosticsModel(symbols))

    assert not result.selection_history.is_empty()
    assert result.selection_history.schema["custom_factor_score"] == pl.Float64
    assert result.selection_history["custom_factor_score"].drop_nulls().len() > 0


def test_benchmark_can_be_outside_tradable_universe() -> None:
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


def test_external_benchmark_is_available_to_regime_detector_only() -> None:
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
