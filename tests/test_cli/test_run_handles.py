from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from quantlab.cli import (
    alpha_commands,
    factor_commands,
    portfolio_commands,
    runs_commands,
    trading_commands,
)
from quantlab.run_ids import short_run_id
from quantlab.settings import settings

runner = CliRunner()


def _run_row(lab: str, run_id: str) -> dict[str, object]:
    return {
        "short_id": short_run_id(lab, run_id),
        "run_id": run_id,
        "path": f"runs/{lab}/{run_id}",
        "model": "risk_parity",
        "strategy": "macd_rsi",
        "symbols": "SPY,QQQ",
        "benchmark": "SPY",
        "universe": "core_etfs",
        "factors": "momentum,low_vol",
        "horizons": "21,63",
        "method": "long_only_top_k",
        "weighting": "top_k",
        "cagr_pct": 1.2,
        "sharpe": 0.8,
        "max_drawdown_pct": -5.0,
        "total_return_pct": 4.0,
        "holdout_sharpe": 0.7,
        "passed": True,
        "has_report": True,
    }


def test_run_tables_show_short_id(monkeypatch: pytest.MonkeyPatch) -> None:
    portfolio_run = _run_row("portfolio", "2026-05-08T13-29_core_etfs_risk_parity")
    factor_run = _run_row("factor", "2026-05-08T13-29_core_etfs_factor_research")
    trading_run = _run_row("trading", "2026-05-08T13-29_active_trading_run")
    alpha_run = _run_row("alpha", "2026-05-08T13-29_core_etfs_alpha")

    monkeypatch.setattr("quantlab.portfolio_lab.run_manager.list_runs", lambda: [portfolio_run])
    monkeypatch.setattr("quantlab.factor_lab.run_manager.list_factor_runs", lambda: [factor_run])
    monkeypatch.setattr("quantlab.trading_lab.run_manager.list_trading_runs", lambda: [trading_run])
    monkeypatch.setattr(alpha_commands, "list_alpha_runs", lambda: [alpha_run])

    portfolio = runner.invoke(portfolio_commands.app, ["runs"])
    factor = runner.invoke(factor_commands.app, ["runs"])
    trading = runner.invoke(trading_commands.app, ["runs"])
    alpha = runner.invoke(alpha_commands.app, ["compare"])

    assert portfolio.exit_code == 0
    assert factor.exit_code == 0
    assert trading.exit_code == 0
    assert alpha.exit_code == 0
    assert "Short ID" in portfolio.output
    assert portfolio_run["short_id"] in portfolio.output
    assert "Short ID" in factor.output
    assert factor_run["short_id"] in factor.output
    assert "Short ID" in trading.output
    assert trading_run["short_id"] in trading.output
    assert "Short ID" in alpha.output
    assert alpha_run["short_id"] in alpha.output


def _make_portfolio_run(root: Path, run_id: str) -> Path:
    run_dir = root / "portfolio" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps({"sharpe": 1.0}), encoding="utf-8")
    (run_dir / "metadata.json").write_text(
        json.dumps({"run_id": run_id, "run_type": "portfolio"}),
        encoding="utf-8",
    )
    pl.DataFrame({"timestamp": [datetime(2024, 1, 1)], "portfolio_value": [1.0]}).write_parquet(
        run_dir / "equity_curve.parquet"
    )
    pl.DataFrame(
        {"timestamp": [datetime(2024, 1, 1)], "symbol": ["SPY"], "weight": [1.0]}
    ).write_parquet(run_dir / "weights.parquet")
    (run_dir / "report.html").write_text("<html></html>", encoding="utf-8")
    return run_dir


def test_runs_open_path_only_resolves_portfolio_short_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runs_dir", tmp_path)
    run_dir = _make_portfolio_run(tmp_path, "2026-05-08T13-29_core_etfs_risk_parity")
    short_id = short_run_id("portfolio", run_dir.name)

    result = runner.invoke(runs_commands.app, ["open", short_id, "--path-only"])

    assert result.exit_code == 0
    assert result.output.strip() == str(run_dir / "report.html")


def test_runs_open_path_only_supports_explicit_lab(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runs_dir", tmp_path)
    run_dir = _make_portfolio_run(tmp_path, "2026-05-08T13-29_core_etfs_risk_parity")
    short_id = short_run_id("portfolio", run_dir.name)

    result = runner.invoke(
        runs_commands.app,
        ["open", short_id, "--lab", "portfolio", "--path-only"],
    )

    assert result.exit_code == 0
    assert result.output.strip() == str(run_dir / "report.html")


def test_alpha_report_help_exposes_run_and_open() -> None:
    result = runner.invoke(alpha_commands.app, ["report", "--help"])

    assert result.exit_code == 0
    assert "--run" in result.output
    assert "--open" in result.output
