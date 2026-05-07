from __future__ import annotations

import json
from pathlib import Path

from quantlab.portfolio_lab.run_manager import (
    list_runs,
    organize_runs,
    prune_runs,
    resolve_run_path,
)
from quantlab.trading_lab.run_manager import list_trading_runs, resolve_trading_run


def _run_dir(base: Path, name: str, cagr: float) -> None:
    path = base / name
    path.mkdir(parents=True)
    (path / "metrics.json").write_text(
        json.dumps({
            "cagr_pct": cagr,
            "sharpe": cagr / 10,
            "max_drawdown_pct": -10.0,
            "total_return_pct": cagr * 2,
        }),
        encoding="utf-8",
    )
    (path / "equity_curve.parquet").write_text("")
    (path / "weights.parquet").write_text("")


def test_prune_runs_dry_run_and_delete(tmp_path: Path) -> None:
    _run_dir(tmp_path, "2026-01-03_newest", 3)
    _run_dir(tmp_path, "2026-01-02_middle", 2)
    _run_dir(tmp_path, "2026-01-01_oldest", 1)

    preview = prune_runs(keep=2, runs_dir=tmp_path, dry_run=True)

    assert [r["run_id"] for r in preview] == ["2026-01-01_oldest"]
    assert (tmp_path / "2026-01-01_oldest").exists()

    removed = prune_runs(keep=2, runs_dir=tmp_path, dry_run=False)

    assert [r["run_id"] for r in removed] == ["2026-01-01_oldest"]
    assert not (tmp_path / "2026-01-01_oldest").exists()
    assert len(list_runs(tmp_path)) == 2


def test_list_runs_uses_portfolio_namespace_and_ignores_trading_runs(tmp_path: Path) -> None:
    portfolio_root = tmp_path / "portfolio"
    _run_dir(portfolio_root, "2026-01-03_portfolio_new", 3)
    (portfolio_root / "2026-01-03_portfolio_new" / "equity_curve.parquet").write_text("")
    (portfolio_root / "2026-01-03_portfolio_new" / "weights.parquet").write_text("")

    legacy_port = tmp_path / "2026-01-02_legacy_portfolio"
    legacy_port.mkdir()
    (legacy_port / "metrics.json").write_text(
        json.dumps({"cagr_pct": 2, "sharpe": 0.2, "max_drawdown_pct": -5}),
        encoding="utf-8",
    )
    (legacy_port / "equity_curve.parquet").write_text("")
    (legacy_port / "weights.parquet").write_text("")

    trading = tmp_path / "2026-01-01_trading"
    trading.mkdir()
    (trading / "metrics.json").write_text(json.dumps({"cagr_pct": 99}), encoding="utf-8")
    (trading / "equity_curve.parquet").write_text("")
    (trading / "positions.parquet").write_text("")

    runs = list_runs(tmp_path)
    run_ids = [run["run_id"] for run in runs]

    assert "2026-01-03_portfolio_new" in run_ids
    assert "2026-01-02_legacy_portfolio" in run_ids
    assert "2026-01-01_trading" not in run_ids
    assert resolve_run_path("2026-01-03_portfolio_new", tmp_path) == (
        portfolio_root / "2026-01-03_portfolio_new"
    )


def test_list_runs_includes_report_and_metadata_for_cli_filters(tmp_path: Path) -> None:
    portfolio_root = tmp_path / "portfolio"
    _run_dir(portfolio_root, "2026-01-04_portfolio_meta", 4)
    run_path = portfolio_root / "2026-01-04_portfolio_meta"
    (run_path / "report.html").write_text("")
    (run_path / "metadata.json").write_text(
        json.dumps({
            "run_type": "portfolio",
            "config": {
                "name": "Core Momentum",
                "symbols": ["SPY", "QQQ"],
                "benchmark": "SPY",
            },
            "model": {"name": "momentum"},
        }),
        encoding="utf-8",
    )

    runs = list_runs(tmp_path)

    assert runs[0]["model"] == "momentum"
    assert runs[0]["symbols"] == "SPY,QQQ"
    assert runs[0]["has_report"] is True
    assert resolve_run_path("portfolio_meta", tmp_path) == run_path


def test_trading_run_manager_lists_and_resolves_trading_namespace(tmp_path: Path) -> None:
    trading_root = tmp_path / "trading"
    run_path = trading_root / "2026-01-05_trading_macd"
    run_path.mkdir(parents=True)
    (run_path / "report.html").write_text("")
    (run_path / "positions.parquet").write_text("")
    (run_path / "signals.parquet").write_text("")
    (run_path / "config.json").write_text(
        json.dumps({
            "lab_type": "trading",
            "strategy": "macd_rsi",
            "symbols": ["SPY", "QQQ"],
            "benchmark": "SPY",
        }),
        encoding="utf-8",
    )
    (run_path / "metrics.json").write_text(
        json.dumps({
            "cagr_pct": 8.0,
            "sharpe": 0.7,
            "max_drawdown_pct": -12.0,
            "total_return_pct": 16.0,
        }),
        encoding="utf-8",
    )

    runs = list_trading_runs(tmp_path)

    assert runs[0]["strategy"] == "macd_rsi"
    assert runs[0]["symbols"] == "SPY,QQQ"
    assert runs[0]["has_report"] is True
    assert resolve_trading_run("trading_macd", tmp_path) == run_path


def test_organize_runs_moves_legacy_portfolio_and_trading_runs(tmp_path: Path) -> None:
    _run_dir(tmp_path, "2026-01-03_portfolio", 3)
    trading = tmp_path / "2026-01-02_trading"
    trading.mkdir()
    (trading / "report.html").write_text("")
    (trading / "positions.parquet").write_text("")
    (trading / "signals.parquet").write_text("")

    preview = organize_runs(tmp_path, dry_run=True)

    assert {move["lab_type"] for move in preview} == {"portfolio", "trading"}
    assert (tmp_path / "2026-01-03_portfolio").exists()

    moved = organize_runs(tmp_path, dry_run=False)

    assert len(moved) == 2
    assert not (tmp_path / "2026-01-03_portfolio").exists()
    assert (tmp_path / "portfolio" / "2026-01-03_portfolio").exists()
    assert (tmp_path / "trading" / "2026-01-02_trading").exists()
