"""QuantLab CLI — main Typer app with subcommand groups."""

import logging

import typer
from rich.console import Console
from rich.text import Text

from quantlab import __version__

app = typer.Typer(
    name="quantlab",
    help="Local quant research lab: portfolio construction, trading strategies, and risk simulation.",
    rich_markup_mode="rich",
    no_args_is_help=True,
    pretty_exceptions_enable=True,
)

console = Console()

# ── Subcommand groups ─────────────────────────────────────────────────────────

from quantlab.cli import data_commands  # noqa: E402
from quantlab.cli import alpha_commands  # noqa: E402
from quantlab.cli import portfolio_commands  # noqa: E402
from quantlab.cli import factor_commands  # noqa: E402
from quantlab.cli import risk_commands  # noqa: E402
from quantlab.cli import runs_commands  # noqa: E402
from quantlab.cli import trading_commands  # noqa: E402

app.add_typer(data_commands.app, name="data", help="Data ingestion, validation, and queries.")
app.add_typer(alpha_commands.app, name="alpha", help="End-to-end alpha research workflows.")
app.add_typer(portfolio_commands.app, name="portfolio", help="Portfolio backtesting and construction.")
app.add_typer(factor_commands.app, name="factor", help="Factor analysis and multi-factor research.")
app.add_typer(risk_commands.app, name="risk", help="Risk modeling, stress testing, and Monte Carlo.")
app.add_typer(trading_commands.app, name="trading", help="Active trading strategies and event-driven backtesting.")
app.add_typer(runs_commands.app, name="runs", help="Cross-lab run artifact management.")


@app.command("universes")
def universes_cmd() -> None:
    """List available universe configs for --universe options."""
    data_commands.list_universes_cmd()


# ── Version callback ──────────────────────────────────────────────────────────

def _version_callback(value: bool) -> None:
    if value:
        console.print(f"[bold cyan]QuantLab[/bold cyan] v{__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        None, "--version", "-v", callback=_version_callback,
        is_eager=True, help="Show version and exit."
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging."),
) -> None:
    """
    [bold cyan]QuantLab[/bold cyan] — your local quant research platform.

    [dim]Run any command with --help for details.[/dim]
    """
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


if __name__ == "__main__":
    app()
