from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.models.base import AllocationModel
from quantlab.portfolio_lab.models.equal_weight import EqualWeightModel
from quantlab.portfolio_lab.models.inverse_vol import InverseVolatilityModel
from quantlab.portfolio_lab.run_manager import save_run
from quantlab.risk_lab.engine import RiskSimulationConfig, run_risk_simulation
from quantlab.risk_lab.report import generate_risk_report


def _price_matrix(n: int = 220) -> pl.DataFrame:
    start = datetime(2020, 1, 2)
    ts = [start + timedelta(days=i) for i in range(n)]
    x = np.arange(n, dtype=float)
    return pl.DataFrame({
        "timestamp": ts,
        "SPY": (100 + x * 0.12 + np.sin(x / 11) * 2.0).tolist(),
        "BND": (80 + x * 0.04 + np.cos(x / 13) * 0.8).tolist(),
        "GLD": (120 + x * 0.08 + np.sin(x / 9) * 2.5).tolist(),
    })


def _saved_run(tmp_path: Path, model: AllocationModel | None = None) -> Path:
    prices = _price_matrix()
    cfg = BacktestConfig(
        name="Risk Engine Test",
        symbols=["SPY", "BND", "GLD"],
        start_date="2020-01-02",
        rebalance_frequency="monthly",
        benchmark="SPY",
        allocation_lookback=40,
    )
    result = PortfolioBacktester(prices).run(cfg, model or EqualWeightModel())
    return save_run(result, tmp_path / "runs")


def test_replay_simulation_saves_standard_artifacts(tmp_path: Path) -> None:
    run_path = _saved_run(tmp_path)

    result = run_risk_simulation(
        RiskSimulationConfig(
            run_id=str(run_path),
            method="stationary_bootstrap",
            mode="replay",
            n_sims=4,
            seed=123,
            sample_paths=2,
        )
    )

    assert result.mode == "replay"
    assert result.summary["simulations"] == 4
    assert (result.output_dir / "risk_summary.json").exists()
    assert (result.output_dir / "risk_metrics.parquet").exists()
    assert (result.output_dir / "risk_calibration.json").exists()
    assert (result.output_dir / "risk_paths_sample.parquet").exists()
    assert "total_turnover_pct" in result.metrics.columns
    assert result.summary["initial_wealth"] == cfg_initial_capital()

    report = generate_risk_report(result)
    html = report.read_text()
    assert "Risk Assessment Report" in html
    assert "Initial wealth" in html
    assert "Simulated Wealth Paths" in html


def test_auto_legacy_run_falls_back_to_return_level(tmp_path: Path) -> None:
    run_path = tmp_path / "legacy_run"
    run_path.mkdir()
    returns = np.linspace(-0.01, 0.012, 80)
    pl.DataFrame({
        "timestamp": [datetime(2022, 1, 1) + timedelta(days=i) for i in range(80)],
        "daily_return": returns.tolist(),
        "benchmark_return": (returns * 0.8).tolist(),
    }).write_parquet(run_path / "returns.parquet")

    result = run_risk_simulation(
        RiskSimulationConfig(
            run_id=str(run_path),
            method="bootstrap",
            mode="auto",
            n_sims=3,
            seed=9,
            sample_paths=1,
        )
    )

    assert result.mode == "returns"
    assert result.summary["mode"] == "returns"
    assert "Full replay unavailable" in result.calibration["warnings"][0]


def test_return_level_and_replay_are_explicitly_different_modes(tmp_path: Path) -> None:
    run_path = _saved_run(tmp_path, model=InverseVolatilityModel(lookback=30))

    replay = run_risk_simulation(
        RiskSimulationConfig(
            str(run_path),
            method="bootstrap",
            mode="replay",
            n_sims=3,
            seed=1,
            sample_paths=0,
        )
    )
    returns = run_risk_simulation(
        RiskSimulationConfig(
            str(run_path),
            method="bootstrap",
            mode="returns",
            n_sims=3,
            seed=1,
            sample_paths=0,
        )
    )

    assert replay.mode == "replay"
    assert returns.mode == "returns"
    assert replay.calibration["mode"] == "replay"
    assert returns.calibration["mode"] == "returns"


def cfg_initial_capital() -> float:
    return 100_000.0
