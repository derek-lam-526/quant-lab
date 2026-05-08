from __future__ import annotations

from typer.testing import CliRunner

from quantlab.cli.portfolio_commands import app

runner = CliRunner()


def test_portfolio_constituents_help_exposes_run_date_and_limit() -> None:
    result = runner.invoke(app, ["constituents", "--help"])

    assert result.exit_code == 0
    assert "--run" in result.output
    assert "--date" in result.output
    assert "--limit" in result.output
