from __future__ import annotations

from typer.testing import CliRunner

from quantlab.cli.trading_commands import _filter_sort_runs, app


runner = CliRunner()


def test_trading_runs_filter_ignores_benchmark_only_matches() -> None:
    runs = [
        {
            "run_id": "2026-01-01_tsla",
            "strategy": "macd_rsi",
            "symbols": "TSLA",
            "benchmark": "SPY",
        },
        {
            "run_id": "2026-01-02_spy",
            "strategy": "macd_rsi",
            "symbols": "SPY,QQQ",
            "benchmark": "SPY",
        },
    ]

    filtered = _filter_sort_runs(runs, "SPY", "date", True, 10)

    assert [run["run_id"] for run in filtered] == ["2026-01-02_spy"]


def test_trading_runs_filter_supports_multiple_terms() -> None:
    runs = [
        {
            "run_id": "2026-01-01_ko_macd",
            "strategy": "macd_rsi",
            "symbols": "KO",
            "benchmark": "SPY",
        },
        {
            "run_id": "2026-01-02_ko_bollinger",
            "strategy": "bollinger_reversion",
            "symbols": "KO,PEP",
            "benchmark": "SPY",
        },
        {
            "run_id": "2026-01-03_pep_bollinger",
            "strategy": "bollinger_reversion",
            "symbols": "PEP",
            "benchmark": "SPY",
        },
    ]

    filtered = _filter_sort_runs(runs, "KO,bollinger", "date", True, 10)

    assert [run["run_id"] for run in filtered] == ["2026-01-02_ko_bollinger"]


def test_trading_run_uses_s_for_symbols_and_m_for_strategy() -> None:
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--symbols" in result.output
    assert "-s" in result.output
    assert "--strategy" in result.output
    assert "-m" in result.output


def test_trading_run_warns_when_old_s_strategy_alias_is_used() -> None:
    result = runner.invoke(app, ["run", "-s", "bollinger"])

    assert result.exit_code == 1
    assert "-s/--symbols is for tickers now" in result.output
    assert "-m bollinger" in result.output
