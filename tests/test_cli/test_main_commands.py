from __future__ import annotations

from typer.testing import CliRunner

from quantlab.cli.main import app

runner = CliRunner()


def test_top_level_universes_lists_available_configs() -> None:
    result = runner.invoke(app, ["universes"])

    assert result.exit_code == 0
    assert "Available Universes" in result.output
    assert "core_etfs" in result.output
