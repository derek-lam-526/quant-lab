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
    if lab == "alpha":
        from quantlab.alpha_lab.run_manager import list_alpha_runs

        return [{**run, "lab": "alpha"} for run in list_alpha_runs()]
    raise ValueError(f"Unknown lab: {lab}")


def _selected_labs(lab: str) -> list[str]:
    valid = ["portfolio", "trading", "factor", "alpha"]
    if lab == "all":
        return valid
    if lab not in valid:
        raise typer.BadParameter("lab must be one of: all, portfolio, trading, factor, alpha")
    return [lab]


def _resolve_report_path(run: str, lab: str) -> tuple[str, Path]:
    if lab == "portfolio":
        from quantlab.portfolio_lab.run_manager import resolve_run_path

        run_path = resolve_run_path(run)
        report_path = run_path / "report.html"
        if not report_path.exists():
            raise FileNotFoundError(f"Report missing for portfolio run: {run_path}")
        return lab, report_path
    if lab == "factor":
        from quantlab.factor_lab.report import generate_factor_report
        from quantlab.factor_lab.run_manager import resolve_factor_run

        run_path = resolve_factor_run(run)
        report_path = run_path / "report.html"
        if not report_path.exists():
            report_path = generate_factor_report(run_path)
        return lab, report_path
    if lab == "trading":
        from quantlab.trading_lab.run_manager import resolve_trading_run

        run_path = resolve_trading_run(run)
        report_path = run_path / "report.html"
        if not report_path.exists():
            raise FileNotFoundError(f"Report missing for trading run: {run_path}")
        return lab, report_path
    if lab == "alpha":
        from quantlab.alpha_lab.run_manager import resolve_alpha_run

        run_path = resolve_alpha_run(run)
        report_path = run_path / "report.html"
        if not report_path.exists():
            raise FileNotFoundError(
                f"Report missing for alpha run: {run_path}. "
                "Re-run the alpha experiment without --no-report to generate it."
            )
        return lab, report_path
    raise typer.BadParameter("lab must be one of: auto, portfolio, factor, trading, alpha")


def _resolve_report_auto(run: str) -> tuple[str, Path]:
    matches: list[tuple[str, Path]] = []
    ambiguity_errors: list[str] = []
    report_errors: list[str] = []
    for lab in ["portfolio", "factor", "trading", "alpha"]:
        try:
            matches.append(_resolve_report_path(run, lab))
        except FileNotFoundError as exc:
            message = str(exc)
            if message.startswith("Multiple "):
                ambiguity_errors.append(message)
            elif message.startswith("Report missing"):
                report_errors.append(message)
    if ambiguity_errors:
        raise FileNotFoundError("; ".join(ambiguity_errors))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        labels = [f"{lab}: {path.parent.name}" for lab, path in matches]
        raise FileNotFoundError(f"Multiple runs match '{run}': {labels}")
    if report_errors:
        raise FileNotFoundError("; ".join(report_errors))
    raise FileNotFoundError(f"No reportable run found for '{run}'")


@app.command("prune")
def prune_cmd(
    keep: int = typer.Option(20, "--keep", help="Number of newest runs to keep per lab"),
    lab: str = typer.Option(
        "all",
        "--lab",
        help="Run namespace: all | portfolio | trading | factor | alpha",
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


@app.command("open")
def open_cmd(
    run: str = typer.Argument(..., help="Run id, short id, partial id, or run directory"),
    lab: str = typer.Option(
        "auto",
        "--lab",
        help="Run namespace: auto | portfolio | factor | trading | alpha",
    ),
    path_only: bool = typer.Option(
        False,
        "--path-only",
        help="Print the report path without opening",
    ),
) -> None:
    """Open a saved run report without copying the HTML path."""
    import webbrowser

    try:
        if lab == "auto":
            resolved_lab, report_path = _resolve_report_auto(run)
        else:
            resolved_lab, report_path = _resolve_report_path(run, lab)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if path_only:
        typer.echo(str(report_path))
        return
    console.print(f"[dim]Lab:[/dim] [cyan]{resolved_lab}[/cyan]")
    console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
    webbrowser.open(report_path.resolve().as_uri())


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
