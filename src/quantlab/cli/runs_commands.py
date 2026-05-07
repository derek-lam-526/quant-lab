"""CLI commands for cross-lab run artifact management."""

from __future__ import annotations

import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


def _lab_runs(lab: str) -> list[dict]:
    if lab == "portfolio":
        from quantlab.portfolio_lab.run_manager import list_runs

        return [{**run, "lab": "portfolio"} for run in list_runs()]
    if lab == "trading":
        from quantlab.trading_lab.run_manager import list_trading_runs

        return [{**run, "lab": "trading"} for run in list_trading_runs()]
    if lab == "factor":
        from quantlab.factor_lab.run_manager import list_factor_runs

        return [{**run, "lab": "factor"} for run in list_factor_runs()]
    raise ValueError(f"Unknown lab: {lab}")


def _selected_labs(lab: str) -> list[str]:
    valid = ["portfolio", "trading", "factor"]
    if lab == "all":
        return valid
    if lab not in valid:
        raise typer.BadParameter("lab must be one of: all, portfolio, trading, factor")
    return [lab]


@app.command("prune")
def prune_cmd(
    keep: int = typer.Option(20, "--keep", help="Number of newest runs to keep per lab"),
    lab: str = typer.Option(
        "all",
        "--lab",
        help="Run namespace: all | portfolio | trading | factor",
    ),
    yes: bool = typer.Option(False, "--yes", help="Actually delete old run folders"),
) -> None:
    """Preview or delete older saved runs across run namespaces."""
    if keep < 0:
        console.print("[red]--keep must be non-negative.[/red]")
        raise typer.Exit(1)

    removed: list[dict] = []
    for selected in _selected_labs(lab):
        runs = sorted(_lab_runs(selected), key=lambda r: str(r.get("run_id", "")), reverse=True)
        removed.extend(runs[keep:])

    action = "Would remove" if not yes else "Removed"
    if not removed:
        console.print("[green]No old runs to prune.[/green]")
        return

    table = Table(title=f"{action} {len(removed)} old runs", header_style="bold cyan")
    table.add_column("Lab")
    table.add_column("Run ID", style="cyan", max_width=56)
    table.add_column("Path", max_width=72)
    for run in removed:
        table.add_row(str(run.get("lab", "")), str(run.get("run_id", "")), str(run.get("path", "")))
    console.print(table)

    if yes:
        for run in removed:
            path = Path(str(run.get("path", "")))
            if path.exists() and path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
    else:
        console.print("[dim]Dry run only. Re-run with --yes to delete these folders.[/dim]")


@app.command("organize")
@app.command("organise")
def organize_cmd(
    yes: bool = typer.Option(False, "--yes", help="Actually move legacy root runs"),
) -> None:
    """Preview or move legacy root runs into lab-specific namespaces."""
    from quantlab.portfolio_lab.run_manager import organize_runs

    moves = organize_runs(dry_run=not yes)
    action = "Would move" if not yes else "Moved"
    if not moves:
        console.print("[green]No legacy root runs need organizing.[/green]")
        return

    table = Table(title=f"{action} {len(moves)} legacy runs", header_style="bold cyan")
    table.add_column("Run ID", style="cyan", max_width=52)
    table.add_column("Type")
    table.add_column("Target", max_width=72)
    for move in moves:
        table.add_row(move["run_id"], move["lab_type"], move["target"])
    console.print(table)
    if not yes:
        console.print("[dim]Dry run only. Re-run with --yes to move these folders.[/dim]")
