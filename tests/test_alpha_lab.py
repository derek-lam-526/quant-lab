from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from rich.console import Console
from typer.testing import CliRunner

from quantlab.alpha_lab.buckets import build_bucket_constituents
from quantlab.alpha_lab.data_check import run_data_check
from quantlab.alpha_lab.factors import expand_factor_specs, factor_lineage
from quantlab.alpha_lab.options import bucket_method_names
from quantlab.alpha_lab.report import generate_alpha_report
from quantlab.alpha_lab.schemas import AlphaExperimentConfig, BucketPolicyConfig
from quantlab.alpha_lab.wizard import (
    build_alpha_init_config,
    prompt_multi_choice,
    prompt_single_choice,
)
from quantlab.alpha_lab.workflow import _evaluate_approval, run_alpha_experiment
from quantlab.cli.main import app
from quantlab.factor_lab.library import default_factor_specs
from quantlab.factor_lab.registry import FACTOR_REGISTRY, FactorDefinition
from quantlab.factor_lab.schemas import FactorSpec
from quantlab.qdata.storage import DataStore
from quantlab.risk_lab.engine import SUPPORTED_RISK_METHOD_NAMES
from quantlab.risk_lab.registry import SUPPORTED_RISK_METHODS
from quantlab.settings import settings

runner = CliRunner()


def _bars(symbols: list[str], n: int = 90) -> pl.DataFrame:
    start = datetime(2020, 1, 2)
    rows = []
    for sym_idx, symbol in enumerate(symbols):
        drift = 0.0006 + sym_idx * 0.0001
        prices = 100 * np.cumprod(1 + drift + np.sin(np.arange(n) / 13) * 0.0004)
        for idx, price in enumerate(prices):
            rows.append(
                {
                    "symbol": symbol,
                    "timestamp": start + timedelta(days=idx),
                    "timeframe": "1d",
                    "source": "yahoo",
                    "feed": "yahoo",
                    "open": float(price * 0.99),
                    "high": float(price * 1.01),
                    "low": float(price * 0.98),
                    "close": float(price),
                    "adjusted_close": float(price),
                    "volume": 1_000_000 + idx,
                }
            )
    return pl.DataFrame(rows)


def _install_tmp_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "runs_dir", tmp_path / "runs")
    settings.ensure_dirs()


def test_alpha_config_parses_defaults_and_serializes(tmp_path: Path) -> None:
    path = tmp_path / "alpha.yaml"
    path.write_text(
        """
name: sector_test
universe: sector_etfs
horizons: [21, 5, 21]
bucket_policy:
  method: top_quantile
  top_quantile: 0.4
""",
        encoding="utf-8",
    )

    config = AlphaExperimentConfig.from_yaml(path)

    assert config.name == "sector_test"
    assert config.horizons == [5, 21]
    assert config.bucket_policy.method == "top_quantile"
    assert "factor_grid" in config.to_yaml()


def test_alpha_config_treats_latest_dates_as_open_ended(tmp_path: Path) -> None:
    path = tmp_path / "alpha_latest.yaml"
    path.write_text(
        """
name: latest_dates
universe: core_etfs
date_range:
  start: "2015-01-01"
  end: latest
holdout_range:
  start: "2022-01-01"
  end: latest
""",
        encoding="utf-8",
    )

    config = AlphaExperimentConfig.from_yaml(path)

    assert config.date_range.start == "2015-01-01"
    assert config.date_range.end is None
    assert config.holdout_range is not None
    assert config.holdout_range.end is None


def test_alpha_options_are_registry_driven(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        FACTOR_REGISTRY,
        "value",
        FactorDefinition(
            name="value",
            description="Example value factor registered by a future implementation.",
            default_spec=lambda lookback: FactorSpec(
                name="value",
                lookback=min(126, lookback),
                params={"formula": "value"},
            ),
            example_grid={"lookback": [63, 126]},
        ),
    )

    factors = runner.invoke(app, ["alpha", "options", "factors", "--format", "json"])
    buckets = runner.invoke(app, ["alpha", "options", "bucket-policy", "--format", "json"])
    risk = runner.invoke(app, ["alpha", "options", "risk", "--format", "json"])

    assert factors.exit_code == 0
    assert "value" in {row["name"] for row in json.loads(factors.output)}
    assert default_factor_specs(["value"])[0].name == "value"
    assert buckets.exit_code == 0
    assert {row["name"] for row in json.loads(buckets.output)} == set(bucket_method_names())
    assert risk.exit_code == 0
    assert {row["name"] for row in json.loads(risk.output)} == set(SUPPORTED_RISK_METHODS)
    assert set(SUPPORTED_RISK_METHOD_NAMES) == set(SUPPORTED_RISK_METHODS)


def test_alpha_init_validate_and_schema_use_registry_options(tmp_path: Path) -> None:
    config_path = tmp_path / "alpha.yaml"
    schema_path = tmp_path / "alpha.schema.json"

    init = runner.invoke(
        app,
        [
            "alpha",
            "init",
            "--universe",
            "core_etfs",
            "--output",
            str(config_path),
            "--factors",
            "carry",
            "--bucket-method",
            "softmax",
            "--risk-method",
            "garch",
        ],
    )
    validate = runner.invoke(app, ["alpha", "validate", "--config", str(config_path)])
    schema = runner.invoke(app, ["alpha", "schema", "--output", str(schema_path)])

    assert init.exit_code == 0
    config = AlphaExperimentConfig.from_yaml(config_path)
    assert config.factors == ["carry"]
    assert config.bucket_policy.method == "softmax"
    assert config.risk["method"] == "garch"
    assert config.approval_gates["max_average_turnover_pct"] == 150.0
    assert validate.exit_code == 0
    assert schema.exit_code == 0
    assert "properties" in json.loads(schema_path.read_text(encoding="utf-8"))


def test_alpha_init_template_builds_valid_config(tmp_path: Path) -> None:
    config = build_alpha_init_config(
        universe="core_etfs",
        factors=["momentum", "carry"],
        bucket_method="softmax",
        risk_method="garch",
        template="broad_softmax",
    )

    assert config.universe == "core_etfs"
    assert config.factors == ["momentum", "carry"]
    assert config.bucket_policy.method == "softmax"
    assert config.risk["method"] == "garch"
    assert "momentum" in config.factor_grid
    assert AlphaExperimentConfig.model_validate(config.model_dump())


def test_alpha_init_help_exposes_interactive_wizard_options() -> None:
    init_help = runner.invoke(app, ["alpha", "init", "--help"])
    wizard_help = runner.invoke(app, ["alpha", "wizard", "--help"])

    assert init_help.exit_code == 0
    assert "--interactive" in init_help.output
    assert "--template" in init_help.output
    assert "--force" in init_help.output
    assert wizard_help.exit_code == 0
    assert "guided alpha yaml setup wizard" in wizard_help.output.lower()


def test_alpha_wizard_choice_parsing_allows_multi_factor_but_single_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = iter(["1,2,4", "1,2", "2"])
    monkeypatch.setattr("typer.prompt", lambda *args, **kwargs: next(prompts))

    factors = prompt_multi_choice(
        "Choose factors",
        options=["momentum", "low_vol", "trend", "carry"],
        default=["momentum"],
        console=Console(),
    )
    method = prompt_single_choice(
        "Choose bucket method",
        options=["long_only_top_k", "softmax"],
        default="long_only_top_k",
        console=Console(),
    )

    assert factors == ["momentum", "low_vol", "carry"]
    assert method == "softmax"


def test_alpha_wizard_command_writes_config_with_numbered_multiselect(tmp_path: Path) -> None:
    config_path = tmp_path / "wizard_alpha.yaml"
    result = runner.invoke(
        app,
        [
            "alpha",
            "wizard",
            "--universe",
            "core_etfs",
            "--output",
            str(config_path),
            "--force",
        ],
        input="\n1,2,4\n4\n0.5\n2\n0.35\nmonthly\n2015-01-01\n\nn\nn\n100000\n5\n120\ny\n",
    )

    assert result.exit_code == 0
    config = AlphaExperimentConfig.from_yaml(config_path)
    assert config.factors == ["momentum", "low_vol", "short_reversal"]
    assert config.bucket_policy.method == "score_weighted"
    assert config.bucket_policy.top_quantile == pytest.approx(0.5)
    assert config.date_range.start == "2015-01-01"


def test_alpha_validate_suggests_registry_backed_typos(tmp_path: Path) -> None:
    path = tmp_path / "bad_alpha.yaml"
    path.write_text(
        """
name: bad
universe: core_etfs
factors: [momentum]
bucket_policy:
  method: soft-max
risk:
  enabled: true
  method: stationary-bootstrap
""",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["alpha", "validate", "--config", str(path)])

    assert result.exit_code == 1
    assert "softmax" in result.output
    assert "stationary_bootstrap" in result.output


def test_alpha_validate_rejects_unknown_config_fields(tmp_path: Path) -> None:
    path = tmp_path / "bad_field_alpha.yaml"
    path.write_text(
        """
name: bad
universe: core_etfs
da=te_range:
  start: "2020-01-01"
bucket_policy:
  methd: softmax
""",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["alpha", "validate", "--config", str(path)])

    assert result.exit_code == 1
    assert "unknown field 'da=te_range'" in result.output
    assert "date_range" in result.output
    assert "unknown field 'methd'" in result.output
    assert "method" in result.output


def test_alpha_approval_supports_average_turnover_gate() -> None:
    config = AlphaExperimentConfig(
        name="turnover_gate",
        universe="core_etfs",
        approval_gates={
            "max_turnover_pct": 500.0,
            "max_average_turnover_pct": 75.0,
        },
    )

    approval = _evaluate_approval(
        config,
        {
            "sharpe": 1.0,
            "total_turnover_pct": 450.0,
            "average_rebalance_size_pct": 80.0,
        },
        {},
        {},
    )

    checks = {check["name"]: check for check in approval["checks"]}
    assert checks["max_turnover_pct"]["passed"] is True
    assert checks["max_average_turnover_pct"]["passed"] is False
    assert approval["passed"] is False


def test_factor_grid_expansion_records_lineage() -> None:
    specs = expand_factor_specs(
        ["momentum", "trend"],
        {
            "momentum": {"lookback": [63, 126]},
            "trend": {"fast": [20, 50], "slow": [100]},
        },
    )

    names = {spec.name for spec in specs}
    lineage = factor_lineage(specs)

    assert {
        "momentum_lb63",
        "momentum_lb126",
        "trend_fast20_slow100",
        "trend_fast50_slow100",
    } == names
    assert all(row["formula"] in {"momentum", "trend"} for row in lineage)
    assert any(row["required_history"] == 100 for row in lineage)


def test_bucket_policy_supports_top_weighting_and_long_short() -> None:
    scores = {"AAA": 3.0, "BBB": 2.0, "CCC": 1.0, "DDD": -1.0}

    top = build_bucket_constituents(
        scores,
        BucketPolicyConfig(method="long_only_top_k", top_k=2, max_weight=0.60),
    )
    long_short = build_bucket_constituents(
        scores,
        BucketPolicyConfig(method="long_short_quantiles", top_quantile=0.25),
    )

    assert sum(row.final_weight for row in top) == pytest.approx(1.0)
    assert {row.symbol for row in top if row.selected} == {"AAA", "BBB"}
    assert max(row.final_weight for row in top) <= 0.60 + 1e-9
    assert any(row.side == "short" for row in long_short)
    assert sum(abs(row.final_weight) for row in long_short) == pytest.approx(1.0)


def test_data_check_flags_missing_symbols(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    DataStore().write_bars(_bars(["SPY", "QQQ"], n=30), layer="bronze", dataset="bars")
    config = AlphaExperimentConfig(
        name="data_check",
        universe="core_etfs",
        date_range={"start": "2020-01-02", "end": "2020-02-15"},
    )

    result = run_data_check(config)

    assert result.summary["passed"] is False
    assert {"BND", "SGOV", "GLD"}.issubset(set(result.summary["missing_symbols"]))
    assert "adjusted_close_coverage" in result.rows.columns


def test_alpha_run_persists_linked_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    symbols = ["SPY", "QQQ", "BND", "SGOV", "GLD"]
    DataStore().write_bars(_bars(symbols, n=95), layer="bronze", dataset="bars")
    config = AlphaExperimentConfig(
        name="core_alpha_test",
        universe="core_etfs",
        date_range={"start": "2020-01-02", "end": "2020-04-05"},
        holdout_range={"start": "2020-03-12", "end": "2020-04-05"},
        factors=["momentum", "low_vol"],
        factor_grid={"momentum": {"lookback": [10, 20]}, "low_vol": {"lookback": [10]}},
        horizons=[5],
        bucket_policy={"method": "long_only_top_k", "top_k": 2, "min_assets": 3},
        backtest={
            "capital": 100_000.0,
            "rebalance": "monthly",
            "lookback": 20,
            "slippage_bps": 0.0,
        },
        walk_forward={"train_window": 35, "test_window": 15},
        approval_gates={"min_sharpe": -10.0, "max_drawdown_pct": -100.0, "require_holdout": True},
    )

    progress_messages: list[str] = []
    result = run_alpha_experiment(
        config,
        no_report=True,
        progress_callback=progress_messages.append,
    )
    forward = (result.path / "forward_validation.json").read_text(encoding="utf-8")

    assert result.path.exists()
    assert (result.path / "metadata.json").exists()
    assert (result.path / "summary.parquet").exists()
    assert (result.path / "leaderboard.parquet").exists()
    assert (result.path / "combination_leaderboard.parquet").exists()
    assert (result.path / "factor_weights.json").exists()
    assert (result.path / "factor_weights.parquet").exists()
    assert (result.path / "factor_scores.parquet").exists()
    assert (result.path / "composite_scores.parquet").exists()
    assert (result.path / "rebalance_buckets.parquet").exists()
    assert (result.path / "approval.json").exists()
    assert (result.path / "latest_bucket.parquet").exists()
    latest_bucket = pl.read_parquet(result.path / "latest_bucket.parquet")
    rebalance_buckets = pl.read_parquet(result.path / "rebalance_buckets.parquet")
    assert latest_bucket["timestamp"].max() == rebalance_buckets["timestamp"].max()
    assert "training_ends_before_holdout" in forward
    assert "factor_run" in result.artifacts
    assert "portfolio_run" in result.artifacts
    assert "factor_scores" in result.artifacts
    assert "rebalance_buckets" in result.artifacts
    assert any("Running factor research" in message for message in progress_messages)
    assert any("Running portfolio backtest" in message for message in progress_messages)
    assert progress_messages[-1] == "Alpha run complete"


def test_alpha_run_cli_shows_starting_progress_context(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    symbols = ["SPY", "QQQ", "BND", "SGOV", "GLD"]
    DataStore().write_bars(_bars(symbols, n=95), layer="bronze", dataset="bars")
    config_path = tmp_path / "alpha.yaml"
    config_path.write_text(
        AlphaExperimentConfig(
            name="cli_progress_alpha_test",
            universe="core_etfs",
            date_range={"start": "2020-01-02", "end": "2020-04-05"},
            holdout_range={"start": "2020-03-12", "end": "2020-04-05"},
            factors=["momentum"],
            factor_grid={"momentum": {"lookback": [10]}},
            horizons=[5],
            bucket_policy={"method": "long_only_top_k", "top_k": 2, "min_assets": 3},
            backtest={"lookback": 20, "rebalance": "monthly", "slippage_bps": 0.0},
            walk_forward={"train_window": 35, "test_window": 15},
            approval_gates={"min_sharpe": -10.0, "max_drawdown_pct": -100.0},
        ).to_yaml(),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["alpha", "run", "--config", str(config_path), "--no-report"])

    assert result.exit_code == 0
    assert "Starting Alpha Run" in result.output
    assert "Alpha Run Complete" in result.output


def test_alpha_report_includes_investigation_charts(tmp_path: Path) -> None:
    alpha_run = tmp_path / "runs" / "alpha" / "2026-01-01T00-00-00_report_alpha"
    portfolio_run = tmp_path / "runs" / "portfolio" / "portfolio_child"
    alpha_run.mkdir(parents=True)
    portfolio_run.mkdir(parents=True)
    ts = [datetime(2020, 1, 2) + timedelta(days=i) for i in range(20)]
    pl.DataFrame(
        {
            "timestamp": ts,
            "portfolio_value": [100_000.0 + i * 1_000 for i in range(20)],
            "benchmark_value": [100_000.0 + i * 700 for i in range(20)],
        }
    ).write_parquet(portfolio_run / "equity_curve.parquet")
    weight_rows = []
    for idx, timestamp in enumerate(ts):
        for symbol_idx in range(18):
            weight_rows.append(
                {
                    "timestamp": timestamp,
                    "symbol": f"S{symbol_idx:02d}",
                    "weight": 0.15 if symbol_idx == idx % 18 else 0.85 / 17,
                }
            )
    pl.DataFrame(weight_rows).write_parquet(portfolio_run / "weights.parquet")
    pl.DataFrame(
        {
            "timestamp": ts,
            "turnover": [0.0, *[0.05 + i * 0.01 for i in range(19)]],
        }
    ).write_parquet(portfolio_run / "turnover_history.parquet")
    _write_alpha_report_stub(alpha_run, portfolio_run)

    report = generate_alpha_report(alpha_run)
    html = report.read_text(encoding="utf-8")

    assert "Equity And Drawdown" in html
    assert "Portfolio Weights Through Time" in html
    assert "Factor Weights And Drivers" in html
    assert "Composite Scores Over Time" in html
    assert "Selected Score Heatmap" in html
    assert "Factor Score Drilldown" in html
    assert "Investigation Tables" in html
    assert "Other" in html
    assert "alpha-factor-weights" in html
    assert "alpha-composite" in html
    assert "alpha-score-heatmap" in html
    assert "momentum_lb63" in html
    assert "alpha inspect --run 2026-01-01T00-00-00_report_alpha --view bucket" in html


def test_alpha_report_handles_missing_portfolio_chart_artifacts(tmp_path: Path) -> None:
    alpha_run = tmp_path / "runs" / "alpha" / "2026-01-01T00-00-00_missing_alpha"
    alpha_run.mkdir(parents=True)
    _write_alpha_report_stub(
        alpha_run,
        tmp_path / "runs" / "portfolio" / "missing_child",
        include_alpha_diagnostics=False,
    )

    report = generate_alpha_report(alpha_run)
    html = report.read_text(encoding="utf-8")

    assert "Equity And Drawdown" in html
    assert "Portfolio chart artifacts unavailable" in html
    assert "Factor weight diagnostics unavailable" in html
    assert "Composite score diagnostics unavailable" in html
    assert "Selected score diagnostics unavailable" in html
    assert "Factor score drilldown unavailable" in html


def test_alpha_inspect_cli_reads_saved_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    symbols = ["SPY", "QQQ", "BND", "SGOV", "GLD"]
    DataStore().write_bars(_bars(symbols, n=95), layer="bronze", dataset="bars")
    config = AlphaExperimentConfig(
        name="inspect_alpha_test",
        universe="core_etfs",
        date_range={"start": "2020-01-02", "end": "2020-04-05"},
        holdout_range={"start": "2020-03-12", "end": "2020-04-05"},
        factors=["momentum", "low_vol"],
        factor_grid={"momentum": {"lookback": [10]}, "low_vol": {"lookback": [10]}},
        horizons=[5],
        bucket_policy={"method": "softmax", "top_k": 2, "min_assets": 3},
        backtest={"lookback": 20, "rebalance": "monthly", "slippage_bps": 0.0},
        walk_forward={"train_window": 35, "test_window": 15},
        approval_gates={"min_sharpe": -10.0, "max_drawdown_pct": -100.0},
    )
    result = run_alpha_experiment(config, no_report=True)

    help_result = runner.invoke(app, ["alpha", "inspect", "--help"])
    weights = runner.invoke(
        app,
        ["alpha", "inspect", "--run", result.path.name, "--view", "weights"],
    )
    bucket = runner.invoke(
        app,
        [
            "alpha",
            "inspect",
            "--run",
            result.path.name,
            "--view",
            "bucket",
            "--date",
            "latest",
            "--selected-only",
        ],
    )

    assert help_result.exit_code == 0
    assert "weights | scores | bucket" in help_result.output
    assert weights.exit_code == 0
    assert "Factor" in weights.output
    assert bucket.exit_code == 0
    assert "Alpha Bucket" in bucket.output
    assert "yes" in bucket.output


def test_alpha_inspect_date_uses_asof_saved_timestamp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    symbols = ["SPY", "QQQ", "BND", "SGOV", "GLD"]
    DataStore().write_bars(_bars(symbols, n=95), layer="bronze", dataset="bars")
    config = AlphaExperimentConfig(
        name="inspect_asof_alpha_test",
        universe="core_etfs",
        date_range={"start": "2020-01-02", "end": "2020-04-05"},
        holdout_range={"start": "2020-03-12", "end": "2020-04-05"},
        factors=["momentum"],
        factor_grid={"momentum": {"lookback": [10]}},
        horizons=[5],
        bucket_policy={"method": "long_only_top_k", "top_k": 2, "min_assets": 3},
        backtest={"lookback": 20, "rebalance": "monthly", "slippage_bps": 0.0},
        walk_forward={"train_window": 35, "test_window": 15},
        approval_gates={"min_sharpe": -10.0, "max_drawdown_pct": -100.0},
    )
    result = run_alpha_experiment(config, no_report=True)
    buckets = pl.read_parquet(result.path / "rebalance_buckets.parquet")
    request_date = (
        buckets["timestamp"].max().date() + timedelta(days=3)
    ).isoformat()

    bucket = runner.invoke(
        app,
        [
            "alpha",
            "inspect",
            "--run",
            result.path.name,
            "--view",
            "bucket",
            "--date",
            request_date,
            "--selected-only",
        ],
    )
    exact = runner.invoke(
        app,
        [
            "alpha",
            "inspect",
            "--run",
            result.path.name,
            "--view",
            "bucket",
            "--date",
            request_date,
            "--date-mode",
            "exact",
        ],
    )

    assert bucket.exit_code == 0
    assert "Using bucket date" in bucket.output
    assert "Alpha Bucket" in bucket.output
    assert exact.exit_code == 0
    assert "No matching bucket rows found" in exact.output


def test_alpha_inspect_handles_older_runs_without_diagnostics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    run_path = settings.runs_dir / "alpha" / "2026-01-01T00-00-00_old_alpha"
    run_path.mkdir(parents=True)
    (run_path / "metadata.json").write_text(
        json.dumps({"run_id": run_path.name, "run_type": "alpha", "config": {}}),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["alpha", "inspect", "--run", run_path.name, "--view", "weights"])

    assert result.exit_code == 0
    assert "No factor weight diagnostics found" in result.output


def test_alpha_compare_filters_sorting_and_method_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_tmp_settings(monkeypatch, tmp_path)
    _write_alpha_run_stub(
        settings.runs_dir / "alpha" / "2026-01-02T00-00-00_core_softmax",
        universe="core_etfs",
        method="softmax",
        sharpe=1.2,
        passed=True,
        approved=True,
        has_report=True,
    )
    _write_alpha_run_stub(
        settings.runs_dir / "alpha" / "2026-01-01T00-00-00_sector_topk",
        universe="sector_etfs",
        method="long_only_top_k",
        sharpe=0.3,
        passed=False,
        approved=False,
        has_report=False,
    )
    _write_alpha_run_stub(
        settings.runs_dir / "alpha" / "2026-01-03T00-00-00_legacy",
        universe="legacy",
        method=None,
        sharpe=0.8,
        passed=True,
        approved=False,
        has_report=False,
    )

    filtered = runner.invoke(
        app,
        ["alpha", "compare", "--filter", "core,softmax", "--sort", "sharpe"],
    )
    typed = runner.invoke(
        app,
        ["alpha", "compare", "--universe", "core_etfs", "--method", "softmax", "--passed"],
    )
    approved = runner.invoke(app, ["alpha", "compare", "--approved", "--with-report"])
    legacy = runner.invoke(app, ["alpha", "compare", "--filter", "legacy"])

    assert filtered.exit_code == 0
    assert "Method" in filtered.output
    assert "softmax" in filtered.output
    assert "sector_topk" not in filtered.output
    assert typed.exit_code == 0
    assert "softmax" in typed.output
    assert approved.exit_code == 0
    assert "softmax" in approved.output
    assert "top_k" not in approved.output
    assert legacy.exit_code == 0
    assert "n/a" in legacy.output


def test_alpha_cli_help_exposes_workflow_commands() -> None:
    result = runner.invoke(app, ["alpha", "--help"])

    assert result.exit_code == 0
    assert "data-check" in result.output
    assert "inspect" in result.output
    assert "promote" in result.output


def _write_alpha_run_stub(
    path: Path,
    *,
    universe: str,
    method: str | None,
    sharpe: float,
    passed: bool,
    approved: bool,
    has_report: bool,
) -> None:
    path.mkdir(parents=True)
    config: dict[str, object] = {
        "universe": universe,
        "benchmark": "SPY",
    }
    if method is not None:
        config["bucket_policy"] = {"method": method}
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": path.name,
                "run_type": "alpha",
                "name": path.name,
                "config_path": f"configs/alpha/{path.name}.yaml",
                "config": config,
            }
        ),
        encoding="utf-8",
    )
    pl.DataFrame(
        [
            {
                "sharpe": sharpe,
                "cagr_pct": sharpe * 10,
                "max_drawdown_pct": -10.0,
                "holdout_sharpe": sharpe - 0.1,
            }
        ]
    ).write_parquet(path / "summary.parquet")
    (path / "approval.json").write_text(
        json.dumps(
            {
                "status": "approved" if approved else "passed" if passed else "failed",
                "passed": passed,
            }
        ),
        encoding="utf-8",
    )
    if has_report:
        (path / "report.html").write_text("<html></html>", encoding="utf-8")


def _write_alpha_report_stub(
    alpha_run: Path,
    portfolio_run: Path,
    *,
    include_alpha_diagnostics: bool = True,
) -> None:
    (alpha_run / "metadata.json").write_text(
        json.dumps(
            {
                "run_id": alpha_run.name,
                "run_type": "alpha",
                "name": "report_alpha",
                "config_path": "configs/alpha/report_alpha.yaml",
                "config": {
                    "universe": "core_etfs",
                    "benchmark": "SPY",
                    "hypothesis": "Synthetic report test.",
                    "holdout_range": {"start": "2020-01-10"},
                },
                "artifacts": {"portfolio_run": str(portfolio_run)},
            }
        ),
        encoding="utf-8",
    )
    (alpha_run / "approval.json").write_text(
        json.dumps(
            {
                "passed": True,
                "checks": [
                    {
                        "name": "min_sharpe",
                        "passed": True,
                        "actual": 1.0,
                        "threshold": 0.0,
                        "message": "ok",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    pl.DataFrame(
        [
            {
                "sharpe": 1.0,
                "cagr_pct": 12.0,
                "max_drawdown_pct": -5.0,
                "holdout_sharpe": 0.8,
            }
        ]
    ).write_parquet(alpha_run / "summary.parquet")
    pl.DataFrame(
        [
            {
                "symbol": "SPY",
                "status": "pass",
                "total_bars": 20,
                "adjusted_close_coverage": 1.0,
                "benchmark_overlap": 1.0,
            }
        ]
    ).write_parquet(alpha_run / "data_quality.parquet")
    pl.DataFrame(
        [
            {
                "factor": "momentum",
                "horizon": 21,
                "icir": 0.5,
                "cost_adjusted_spread_sharpe": 1.0,
                "turnover": 0.2,
            }
        ]
    ).write_parquet(alpha_run / "leaderboard.parquet")
    if not include_alpha_diagnostics:
        return
    factor_names = [f"factor_{idx}" for idx in range(10)]
    factor_names[0] = "momentum_lb63"
    factor_names[1] = "low_vol_lb21"
    pl.DataFrame(
        [
            {
                "factor": factor,
                "selected_weight": 0.25 / (idx + 1),
                "robust_score": 0.5 + idx * 0.01,
                "component_icir": 0.2 + idx * 0.01,
                "component_spread_sharpe": 0.3 + idx * 0.01,
                "component_turnover_penalty": -0.01 * idx,
                "formula": factor.split("_lb")[0],
                "lookback": 63 + idx,
                "requires_benchmark": idx % 2 == 0,
            }
            for idx, factor in enumerate(factor_names)
        ]
    ).write_parquet(alpha_run / "factor_weights.parquet")
    ts = [datetime(2020, 1, 2) + timedelta(days=i) for i in range(20)]
    symbols = [f"S{idx:02d}" for idx in range(18)]
    pl.DataFrame(
        [
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "composite_score": float(symbol_idx * 0.1 + date_idx * 0.01),
                "rank": symbol_idx + 1,
            }
            for date_idx, timestamp in enumerate(ts)
            for symbol_idx, symbol in enumerate(symbols)
        ]
    ).write_parquet(alpha_run / "composite_scores.parquet")
    pl.DataFrame(
        [
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "factor": factor,
                "score": float(symbol_idx * 0.2 + factor_idx * 0.1 + date_idx * 0.01),
            }
            for date_idx, timestamp in enumerate(ts)
            for symbol_idx, symbol in enumerate(symbols)
            for factor_idx, factor in enumerate(factor_names)
        ]
    ).write_parquet(alpha_run / "factor_scores.parquet")
    rebalance_dates = ts[::5]
    pl.DataFrame(
        [
            {
                "timestamp": timestamp,
                "symbol": symbol,
                "rank": symbol_idx + 1,
                "score": float(symbol_idx * 0.1 + date_idx * 0.05),
                "selected": symbol_idx < 12,
                "side": "long" if symbol_idx < 12 else "",
                "pre_policy_weight": 0.08 if symbol_idx < 12 else 0.0,
                "final_weight": 0.08 if symbol_idx < 12 else 0.0,
                "exclusion_reason": "" if symbol_idx < 12 else "not_selected",
                "asset_class": "synthetic",
            }
            for date_idx, timestamp in enumerate(rebalance_dates)
            for symbol_idx, symbol in enumerate(symbols)
        ]
    ).write_parquet(alpha_run / "rebalance_buckets.parquet")
