from __future__ import annotations

from typer.testing import CliRunner

from quantlab.cli.factor_commands import app

runner = CliRunner()


def test_factor_run_help_exposes_unified_config_and_analytics_options() -> None:
    result = runner.invoke(app, ["run", "--help"])

    assert result.exit_code == 0
    assert "--config" in result.output
    assert "--quantiles" in result.output
    assert "--winsorize-pct" in result.output
    assert "--zscore-method" in result.output
    assert "--cost-bps" in result.output


def test_factor_constituents_help_exposes_filters() -> None:
    result = runner.invoke(app, ["constituents", "--help"])

    assert result.exit_code == 0
    assert "--run" in result.output
    assert "--factor" in result.output
    assert "--date" in result.output
    assert "--quantile" in result.output
