"""CLI commands for end-to-end alpha research workflows."""

from __future__ import annotations

import json
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import polars as pl
import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from quantlab.alpha_lab.data_check import run_data_check
from quantlab.alpha_lab.options import option_records, valid_choice_map
from quantlab.alpha_lab.run_manager import list_alpha_runs, resolve_alpha_run
from quantlab.alpha_lab.schemas import AlphaExperimentConfig, BucketPolicyConfig
from quantlab.alpha_lab.wizard import (
    INIT_TEMPLATES,
    build_alpha_init_config,
    run_alpha_init_wizard,
)
from quantlab.alpha_lab.workflow import run_alpha_experiment
from quantlab.factor_lab.registry import FACTOR_REGISTRY
from quantlab.risk_lab.registry import SUPPORTED_RISK_METHODS

app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


@app.command("init")
def init_cmd(
    universe: str | None = typer.Option(
        None, "--universe", "-u", help="Universe name from configs/universes/"
    ),
    output: Path = typer.Option(
        Path("alpha.yaml"), "--output", "-o", help="Output YAML config path"
    ),
    name: str | None = typer.Option(None, "--name", help="Experiment name"),
    template: str = typer.Option(
        "balanced_rotation",
        "--template",
        help=f"Starter template: {', '.join(INIT_TEMPLATES)}",
    ),
    factors: str = typer.Option(
        "momentum,low_vol,trend",
        "--factors",
        help="Comma-separated registered factors for the starter config",
    ),
    bucket_method: str = typer.Option(
        "long_only_top_k",
        "--bucket-method",
        help="Bucket method; run `quantlab alpha options bucket-policy`",
    ),
    risk_method: str = typer.Option(
        "stationary_bootstrap",
        "--risk-method",
        help="Risk method; run `quantlab alpha options risk`",
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Launch a guided setup with numbered choices and multi-select factors",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="In interactive mode, overwrite output without asking",
    ),
) -> None:
    """Create a starter alpha experiment YAML config."""

    if interactive:
        config = run_alpha_init_wizard(
            console=console,
            output=output,
            universe=universe,
            name=name,
            template=template,
            force=force,
        )
        _write_alpha_config(config, output)
        return

    if universe is None:
        raise typer.BadParameter("--universe is required unless --interactive is used")
    factor_list = [item.strip() for item in factors.split(",") if item.strip()]
    choices = valid_choice_map()
    for factor in factor_list:
        if factor not in FACTOR_REGISTRY:
            raise typer.BadParameter(_choice_error("factors", factor, choices["factors"]))
    if bucket_method not in choices["bucket_policy.method"]:
        raise typer.BadParameter(
            _choice_error("bucket_policy.method", bucket_method, choices["bucket_policy.method"])
        )
    if risk_method not in SUPPORTED_RISK_METHODS:
        raise typer.BadParameter(_choice_error("risk.method", risk_method, choices["risk.method"]))
    config = build_alpha_init_config(
        universe=universe,
        name=name,
        factors=factor_list,
        bucket_method=bucket_method,
        risk_method=risk_method,
        template=template,
    )
    _write_alpha_config(config, output)


@app.command("wizard")
def wizard_cmd(
    universe: str | None = typer.Option(
        None, "--universe", "-u", help="Universe name from configs/universes/"
    ),
    output: Path = typer.Option(
        Path("alpha.yaml"), "--output", "-o", help="Output YAML config path"
    ),
    name: str | None = typer.Option(None, "--name", help="Experiment name"),
    template: str = typer.Option(
        "balanced_rotation",
        "--template",
        help=f"Starter template: {', '.join(INIT_TEMPLATES)}",
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite output without asking"),
) -> None:
    """Launch the guided alpha YAML setup wizard."""

    config = run_alpha_init_wizard(
        console=console,
        output=output,
        universe=universe,
        name=name,
        template=template,
        force=force,
    )
    _write_alpha_config(config, output)


def _write_alpha_config(config: AlphaExperimentConfig, output: Path) -> None:
    """Persist an alpha config and print the next useful commands."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(config.to_yaml(), encoding="utf-8")
    console.print(f"[green]Alpha config written:[/green] [cyan]{output}[/cyan]")
    console.print(
        "[dim]Next:[/dim] "
        f"[cyan]quantlab alpha validate --config {output}[/cyan]  |  "
        f"[cyan]quantlab alpha data-check --config {output}[/cyan]  |  "
        f"[cyan]quantlab alpha run --config {output}[/cyan]"
    )


@app.command("data-check")
def data_check_cmd(
    config_path: Path = typer.Option(..., "--config", "-c", help="Alpha experiment YAML config"),
) -> None:
    """Validate data readiness before running an alpha experiment."""

    config = AlphaExperimentConfig.from_yaml(config_path)
    result = run_data_check(config)
    s = result.summary
    console.print(
        Panel(
            f"[bold cyan]Alpha Data Check[/bold cyan]\n"
            f"Universe: {s['universe']} | Benchmark: {s['benchmark']} | "
            f"Present: {s['present_count']}/{s['requested_count']} | "
            f"Status: {'PASS' if s['passed'] else 'FAIL'}",
            border_style="cyan",
        )
    )
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Symbol")
    table.add_column("Status")
    table.add_column("Bars", justify="right")
    table.add_column("First")
    table.add_column("Last")
    table.add_column("Adj Close", justify="right")
    table.add_column("Bench Overlap", justify="right")
    for row in result.rows.to_dicts():
        table.add_row(
            str(row["symbol"]),
            str(row["status"]),
            f"{int(row['total_bars']):,}",
            str(row["first_bar"])[:10] if row["first_bar"] else "n/a",
            str(row["last_bar"])[:10] if row["last_bar"] else "n/a",
            f"{float(row['adjusted_close_coverage']) * 100:.1f}%",
            f"{float(row['benchmark_overlap']) * 100:.1f}%",
        )
    console.print(table)
    if s["missing_symbols"]:
        console.print(f"[yellow]Missing symbols:[/yellow] {', '.join(s['missing_symbols'])}")


@app.command("options")
def options_cmd(
    category: str = typer.Argument(
        "all",
        help="all | bucket-policy | factors | risk | misc",
    ),
    output_format: str = typer.Option(
        "table",
        "--format",
        help="table | yaml | json",
    ),
) -> None:
    """Show valid YAML options from QuantLab's source registries."""

    try:
        records = option_records(category)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    rows = [record.to_dict() for record in records]
    if output_format == "json":
        typer.echo(json.dumps(rows, indent=2, default=str))
        return
    if output_format == "yaml":
        typer.echo(yaml.safe_dump({category: rows}, sort_keys=False))
        return
    if output_format != "table":
        raise typer.BadParameter("--format must be table, yaml, or json")

    table = Table(title=f"Alpha Config Options: {category}", header_style="bold cyan")
    table.add_column("Category")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("Best For")
    table.add_column("Key Params")
    for row in rows:
        table.add_row(
            str(row["category"]),
            str(row["name"]),
            str(row["description"]),
            str(row.get("best_for") or ""),
            ", ".join(str(item) for item in row.get("key_params", [])),
        )
    console.print(table)


@app.command("validate")
def validate_cmd(
    config_path: Path = typer.Option(..., "--config", "-c", help="Alpha experiment YAML config"),
) -> None:
    """Validate an alpha YAML config and show registry-backed suggestions."""

    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        console.print("[red]Config must be a YAML mapping.[/red]")
        raise typer.Exit(1)
    alpha_payload = payload.get("alpha", payload)
    if not isinstance(alpha_payload, dict):
        console.print("[red]Config must be a YAML mapping.[/red]")
        raise typer.Exit(1)

    choice_errors = [*_unknown_field_errors(alpha_payload), *_choice_errors(alpha_payload)]
    try:
        config = AlphaExperimentConfig.model_validate(alpha_payload)
    except ValidationError as exc:
        console.print("[red]Alpha config failed schema validation.[/red]")
        for error in exc.errors():
            loc = ".".join(str(part) for part in error.get("loc", ()))
            console.print(f"  - {loc}: {error.get('msg')}")
        choice_errors.extend(_unknown_field_errors(alpha_payload))
        choice_errors.extend(_choice_errors(alpha_payload))
        _print_choice_errors(choice_errors)
        raise typer.Exit(1)

    if choice_errors:
        _print_choice_errors(choice_errors)
        raise typer.Exit(1)

    warnings = _config_warnings(config)
    console.print(f"[green]Alpha config is valid:[/green] [cyan]{config_path}[/cyan]")
    for warning in warnings:
        console.print(f"[yellow]Warning:[/yellow] {warning}")


@app.command("schema")
def schema_cmd(
    output: Path = typer.Option(
        Path("docs/alpha_config.schema.json"),
        "--output",
        "-o",
        help="Output JSON Schema path",
    ),
) -> None:
    """Write JSON Schema for editor autocomplete and validation."""

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(AlphaExperimentConfig.model_json_schema(), indent=2),
        encoding="utf-8",
    )
    console.print(f"[green]Alpha config schema written:[/green] [cyan]{output}[/cyan]")


@app.command("run")
def run_cmd(
    config_path: Path = typer.Option(..., "--config", "-c", help="Alpha experiment YAML config"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation"),
) -> None:
    """Run the full alpha research pipeline."""

    config = AlphaExperimentConfig.from_yaml(config_path)
    console.print(
        Panel(
            f"[bold cyan]Starting Alpha Run[/bold cyan]\n"
            f"Config: [cyan]{config_path}[/cyan]\n"
            f"Universe: [yellow]{config.universe}[/yellow]  |  "
            f"Factors: [yellow]{', '.join(config.factors)}[/yellow]\n"
            "[dim]This can take a little while; progress will update below.[/dim]",
            border_style="cyan",
        )
    )
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Preparing alpha run...", total=None)

        def update(message: str) -> None:
            progress.update(task, description=message)

        result = run_alpha_experiment(
            config,
            config_path=config_path,
            no_report=no_report,
            progress_callback=update,
        )
    row = result.summary.row(0, named=True)
    console.print(
        Panel(
            f"[bold cyan]Alpha Run Complete[/bold cyan]\n"
            f"Run: {result.path.name}\n"
            f"Sharpe: {float(row.get('sharpe', 0.0)):.3f} | "
            f"CAGR: {float(row.get('cagr_pct', 0.0)):+.2f}% | "
            f"Max DD: {float(row.get('max_drawdown_pct', 0.0)):.2f}% | "
            f"Approval: {'PASS' if result.approval.get('passed') else 'FAIL'}",
            border_style="cyan",
        )
    )
    console.print(f"[dim]Alpha run saved to:[/dim] [cyan]{result.path}[/cyan]")
    if "alpha_report" in result.artifacts:
        console.print(f"[dim]Report:[/dim] [cyan]{result.artifacts['alpha_report']}[/cyan]")


@app.command("compare")
def compare_cmd(
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum runs to show"),
    query: str | None = typer.Option(
        None,
        "--filter",
        "-f",
        help="Comma-separated filters across run id, name, universe, method, status",
    ),
    universe: str | None = typer.Option(None, "--universe", "-u", help="Universe filter"),
    method: str | None = typer.Option(None, "--method", help="Bucket policy method filter"),
    passed: bool = typer.Option(False, "--passed", help="Show only gate-passing runs"),
    approved: bool = typer.Option(False, "--approved", help="Show only promoted runs"),
    with_report: bool = typer.Option(False, "--with-report", help="Show only runs with reports"),
    sort_by: str = typer.Option(
        "date",
        "--sort",
        help="date | sharpe | cagr | drawdown | holdout | method | universe",
    ),
    ascending: bool = typer.Option(False, "--asc", help="Sort ascending"),
) -> None:
    """Compare saved alpha experiments."""

    all_runs = list_alpha_runs()
    runs = _filter_sort_alpha_runs(
        all_runs,
        query=query,
        universe=universe,
        method=method,
        passed=passed,
        approved=approved,
        with_report=with_report,
        sort_by=sort_by,
        descending=not ascending,
        limit=limit,
    )
    if not runs:
        console.print("[yellow]No alpha runs found.[/yellow]")
        return
    table = Table(title="Saved Alpha Runs", header_style="bold cyan")
    table.add_column("Short ID", style="cyan", no_wrap=True)
    table.add_column("Run ID", style="cyan", max_width=24)
    table.add_column("Universe", max_width=12)
    table.add_column("Method", max_width=18, no_wrap=True)
    table.add_column("Weighting", max_width=14, no_wrap=True)
    table.add_column("Sharpe", justify="right")
    table.add_column("CAGR", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Holdout", justify="right")
    table.add_column("Passed", justify="center")
    for run in runs:
        table.add_row(
            str(run.get("short_id", "")),
            str(run["run_id"]),
            str(run.get("universe") or "n/a"),
            str(run.get("method") or "n/a"),
            str(run.get("weighting") or "n/a"),
            _fmt(run.get("sharpe"), "{:.3f}"),
            _fmt(run.get("cagr_pct"), "{:+.2f}%"),
            _fmt(run.get("max_drawdown_pct"), "{:.2f}%"),
            _fmt(run.get("holdout_sharpe"), "{:.3f}"),
            "yes" if run.get("passed") else "no",
        )
    console.print(table)
    if len(all_runs) > limit:
        console.print(f"[dim]Showing {len(runs)} of {len(all_runs)} alpha runs.[/dim]")


@app.command("inspect")
def inspect_cmd(
    run: str = typer.Option(..., "--run", help="Alpha run id, partial id, or run directory"),
    view: str = typer.Option("bucket", "--view", help="weights | scores | bucket"),
    date: str = typer.Option("latest", "--date", help="latest or YYYY-MM-DD"),
    date_mode: str = typer.Option(
        "asof",
        "--date-mode",
        help="Date matching: exact | asof | nearest",
    ),
    symbol: str | None = typer.Option(None, "--symbol", help="Filter to one symbol"),
    factor: str | None = typer.Option(None, "--factor", help="Factor name, or composite"),
    selected_only: bool = typer.Option(
        False,
        "--selected-only",
        help="For bucket view, show only selected assets",
    ),
    limit: int = typer.Option(25, "--limit", "-n", help="Maximum rows to show"),
) -> None:
    """Inspect saved factor weights, scores, or bucket decisions for an alpha run."""

    run_path = resolve_alpha_run(run)
    view_key = view.strip().lower()
    if view_key == "weights":
        _inspect_weights(run_path, limit=limit)
    elif view_key == "scores":
        _inspect_scores(
            run_path,
            date=date,
            date_mode=date_mode,
            symbol=symbol,
            factor=factor,
            limit=limit,
        )
    elif view_key == "bucket":
        _inspect_bucket(
            run_path,
            date=date,
            date_mode=date_mode,
            symbol=symbol,
            selected_only=selected_only,
            limit=limit,
        )
    else:
        raise typer.BadParameter("--view must be weights, scores, or bucket")


@app.command("report")
def report_cmd(
    run: str = typer.Option(
        ...,
        "--run",
        help="Alpha run id, short id, partial id, or run directory",
    ),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report in a browser"),
) -> None:
    """Show the report path for a saved alpha run."""
    import webbrowser

    run_path = resolve_alpha_run(run)
    report_path = run_path / "report.html"
    if not report_path.exists():
        console.print(f"[red]Report missing for alpha run:[/red] {run_path}")
        console.print("[dim]Re-run the alpha experiment without --no-report to generate it.[/dim]")
        raise typer.Exit(1)
    console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
    console.print(f"[dim]Open with:[/dim]  open {report_path}")
    if open_report:
        webbrowser.open(report_path.resolve().as_uri())


@app.command("promote")
def promote_cmd(
    run: str = typer.Option(..., "--run", help="Alpha run id, partial id, or run directory"),
) -> None:
    """Mark an alpha experiment as approved when all gates pass."""

    run_path = resolve_alpha_run(run)
    approval_path = run_path / "approval.json"
    if not approval_path.exists():
        console.print(f"[red]Approval artifact missing for alpha run:[/red] {run_path}")
        raise typer.Exit(1)
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if not approval.get("passed"):
        console.print("[red]Cannot promote: approval gates failed.[/red]")
        for check in approval.get("checks", []):
            if not check.get("passed"):
                console.print(
                    f"  - {check.get('name')}: {check.get('actual')} vs {check.get('threshold')}"
                )
        raise typer.Exit(1)
    approval["status"] = "approved"
    approval["approved_at"] = datetime.now().isoformat(timespec="seconds")
    approval_path.write_text(json.dumps(approval, indent=2, default=str), encoding="utf-8")
    console.print(f"[green]Promoted alpha run:[/green] [cyan]{run_path.name}[/cyan]")


def _fmt(value: object, pattern: str) -> str:
    if value is None:
        return "n/a"
    try:
        return pattern.format(float(value))
    except (TypeError, ValueError):
        return "n/a"


def _filter_sort_alpha_runs(
    runs: list[dict[str, Any]],
    *,
    query: str | None,
    universe: str | None,
    method: str | None,
    passed: bool,
    approved: bool,
    with_report: bool,
    sort_by: str,
    descending: bool,
    limit: int,
) -> list[dict[str, Any]]:
    if query:
        terms = [term.strip().lower() for term in query.split(",") if term.strip()]
        runs = [
            run
            for run in runs
            if all(
                term
                in " ".join(
                    str(run.get(key, "")).lower()
                    for key in (
                        "run_id",
                        "name",
                        "universe",
                        "method",
                        "weighting",
                        "config_path",
                        "passed",
                        "approved",
                    )
                )
                for term in terms
            )
        ]
    if universe:
        runs = [run for run in runs if str(run.get("universe", "")).lower() == universe.lower()]
    if method:
        runs = [run for run in runs if str(run.get("method", "")).lower() == method.lower()]
    if passed:
        runs = [run for run in runs if bool(run.get("passed"))]
    if approved:
        runs = [run for run in runs if bool(run.get("approved"))]
    if with_report:
        runs = [run for run in runs if bool(run.get("has_report"))]

    sort_key = {
        "date": "run_id",
        "sharpe": "sharpe",
        "cagr": "cagr_pct",
        "drawdown": "max_drawdown_pct",
        "holdout": "holdout_sharpe",
        "method": "method",
        "universe": "universe",
    }.get(sort_by, "run_id")

    def key(run: dict[str, Any]) -> str | float:
        value = run.get(sort_key)
        if value is None:
            return -float("inf") if descending else float("inf")
        if isinstance(value, (int, float, str)):
            return value
        return str(value)

    return sorted(runs, key=key, reverse=descending)[:limit]


def _inspect_weights(run_path: Path, *, limit: int) -> None:
    path = run_path / "factor_weights.parquet"
    if path.exists():
        data = pl.read_parquet(path)
    else:
        json_path = run_path / "factor_weights.json"
        if not json_path.exists():
            _missing_diagnostic("factor weight diagnostics", run_path)
            return
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        weights = payload.get("weights", {})
        scores = payload.get("factor_scores", {})
        data = pl.DataFrame(
            [
                {
                    "factor": factor,
                    "selected_weight": weight,
                    "robust_score": scores.get(factor),
                }
                for factor, weight in weights.items()
            ]
        )
    if data.is_empty():
        console.print("[yellow]No factor weights saved for this run.[/yellow]")
        return
    table = Table(title=f"Alpha Factor Weights: {run_path.name}", header_style="bold cyan")
    table.add_column("Factor")
    table.add_column("Weight", justify="right")
    table.add_column("Robust", justify="right")
    table.add_column("Formula")
    table.add_column("Required", justify="right")
    for row in data.sort("selected_weight", descending=True).head(limit).to_dicts():
        table.add_row(
            str(row.get("factor", "")),
            _fmt(row.get("selected_weight"), "{:.4f}"),
            _fmt(row.get("robust_score"), "{:.4f}"),
            str(row.get("formula") or "n/a"),
            _fmt(row.get("required_history"), "{:.0f}"),
        )
    console.print(table)


def _inspect_scores(
    run_path: Path,
    *,
    date: str,
    date_mode: str,
    symbol: str | None,
    factor: str | None,
    limit: int,
) -> None:
    factor_key = factor.strip() if factor else None
    if factor_key and factor_key.lower() != "composite":
        path = run_path / "factor_scores.parquet"
        score_col = "score"
    else:
        path = run_path / "composite_scores.parquet"
        score_col = "composite_score"
    if not path.exists():
        _missing_diagnostic("score diagnostics", run_path)
        return
    data = pl.read_parquet(path)
    if factor_key and factor_key.lower() != "composite" and "factor" in data.columns:
        data = data.filter(pl.col("factor") == factor_key)
    if symbol:
        data = data.filter(pl.col("symbol") == symbol.upper())
    data, resolved_date = _filter_by_date(data, date, date_mode=date_mode)
    if data.is_empty():
        console.print("[yellow]No matching score rows found.[/yellow]")
        return
    _print_resolved_date_notice(date, resolved_date, label="score")
    sort_cols = ["rank", "symbol"] if "rank" in data.columns else ["symbol"]
    data = data.sort(sort_cols).head(limit)
    table = Table(title=f"Alpha Scores: {run_path.name}", header_style="bold cyan")
    table.add_column("Date")
    table.add_column("Symbol")
    if "factor" in data.columns:
        table.add_column("Factor")
    table.add_column("Score", justify="right")
    if "rank" in data.columns:
        table.add_column("Rank", justify="right")
    for row in data.to_dicts():
        values = [
            str(row.get("timestamp"))[:10],
            str(row.get("symbol", "")),
        ]
        if "factor" in data.columns:
            values.append(str(row.get("factor", "")))
        values.append(_fmt(row.get(score_col), "{:+.4f}"))
        if "rank" in data.columns:
            values.append(_fmt(row.get("rank"), "{:.0f}"))
        table.add_row(*values)
    console.print(table)


def _inspect_bucket(
    run_path: Path,
    *,
    date: str,
    date_mode: str,
    symbol: str | None,
    selected_only: bool,
    limit: int,
) -> None:
    path = run_path / "rebalance_buckets.parquet"
    if not path.exists():
        path = run_path / "latest_bucket.parquet"
    if not path.exists():
        _missing_diagnostic("bucket diagnostics", run_path)
        return
    data = pl.read_parquet(path)
    data, resolved_date = _filter_by_date(data, date, date_mode=date_mode)
    if symbol:
        data = data.filter(pl.col("symbol") == symbol.upper())
    if selected_only and "selected" in data.columns:
        data = data.filter(pl.col("selected"))
    if data.is_empty():
        console.print("[yellow]No matching bucket rows found.[/yellow]")
        return
    _print_resolved_date_notice(date, resolved_date, label="bucket")
    data = data.sort(["rank", "symbol"]).head(limit)
    table = Table(title=f"Alpha Bucket: {run_path.name}", header_style="bold cyan")
    table.add_column("Date")
    table.add_column("Symbol")
    table.add_column("Rank", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Selected", justify="center")
    table.add_column("Side")
    table.add_column("Pre Weight", justify="right")
    table.add_column("Final Weight", justify="right")
    table.add_column("Reason")
    for row in data.to_dicts():
        table.add_row(
            str(row.get("timestamp"))[:10],
            str(row.get("symbol", "")),
            _fmt(row.get("rank"), "{:.0f}"),
            _fmt(row.get("score"), "{:+.4f}"),
            "yes" if row.get("selected") else "no",
            str(row.get("side") or "n/a"),
            _fmt(row.get("pre_policy_weight"), "{:.4f}"),
            _fmt(row.get("final_weight"), "{:.4f}"),
            str(row.get("exclusion_reason") or ""),
        )
    console.print(table)


def _filter_by_date(
    data: pl.DataFrame,
    date: str,
    *,
    date_mode: str,
) -> tuple[pl.DataFrame, str | None]:
    if data.is_empty() or "timestamp" not in data.columns:
        return data, None
    if date == "latest":
        latest = data["timestamp"].max()
        return data.filter(pl.col("timestamp") == latest), str(latest)[:10]
    mode = date_mode.strip().lower()
    if mode not in {"exact", "asof", "nearest"}:
        raise typer.BadParameter("--date-mode must be exact, asof, or nearest")

    dated = data.with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%d").alias("_date"))
    available = dated.select("_date").unique().sort("_date")["_date"].to_list()
    if date in available:
        return dated.filter(pl.col("_date") == date).drop("_date"), date
    if mode == "exact":
        return dated.clear().drop("_date"), None
    if mode == "asof":
        candidates = [item for item in available if item <= date]
        if not candidates:
            return dated.clear().drop("_date"), None
        resolved = candidates[-1]
    else:
        resolved = min(available, key=lambda item: abs(_date_ordinal(item) - _date_ordinal(date)))
    return dated.filter(pl.col("_date") == resolved).drop("_date"), resolved


def _date_ordinal(value: str) -> int:
    return datetime.fromisoformat(value).date().toordinal()


def _print_resolved_date_notice(requested: str, resolved: str | None, *, label: str) -> None:
    if requested == "latest" or resolved is None or requested == resolved:
        return
    console.print(
        f"[dim]Using {label} date {resolved} for requested date {requested}.[/dim]"
    )


def _missing_diagnostic(label: str, run_path: Path) -> None:
    console.print(
        f"[yellow]No {label} found for this alpha run.[/yellow]\n"
        f"[dim]Run may be from before alpha diagnostics were added: {run_path}[/dim]"
    )


def _choice_errors(config: dict[str, Any]) -> list[str]:
    choices = valid_choice_map()
    errors = []
    for factor in config.get("factors", []) or []:
        if str(factor) not in choices["factors"]:
            errors.append(_choice_error("factors", str(factor), choices["factors"]))
    bucket_policy = config.get("bucket_policy", {}) or {}
    _append_choice_error(
        errors,
        "bucket_policy.method",
        bucket_policy.get("method"),
        choices["bucket_policy.method"],
    )
    _append_choice_error(
        errors,
        "bucket_policy.rebalance_frequency",
        bucket_policy.get("rebalance_frequency"),
        choices["bucket_policy.rebalance_frequency"],
    )
    risk = config.get("risk", {}) or {}
    _append_choice_error(errors, "risk.method", risk.get("method"), choices["risk.method"])
    _append_choice_error(errors, "risk.mode", risk.get("mode"), choices["risk.mode"])
    preprocessing = config.get("preprocessing", {}) or {}
    _append_choice_error(
        errors,
        "preprocessing.zscore_method",
        preprocessing.get("zscore_method"),
        choices["preprocessing.zscore_method"],
    )
    _append_choice_error(errors, "data_layer", config.get("data_layer"), choices["data_layer"])
    backtest = config.get("backtest", {}) or {}
    _append_choice_error(
        errors,
        "backtest.rebalance",
        backtest.get("rebalance"),
        choices["backtest.rebalance"],
    )
    _append_choice_error(
        errors,
        "backtest.rebalance_day",
        backtest.get("rebalance_day"),
        choices["backtest.rebalance_day"],
    )
    return errors


def _unknown_field_errors(config: dict[str, Any]) -> list[str]:
    errors = []
    errors.extend(_unknown_keys("alpha", config, AlphaExperimentConfig.model_fields))
    for field, model in {
        "date_range": AlphaExperimentConfig.model_fields["date_range"].annotation,
        "holdout_range": AlphaExperimentConfig.model_fields["date_range"].annotation,
        "bucket_policy": BucketPolicyConfig,
    }.items():
        payload = config.get(field)
        if isinstance(payload, dict) and hasattr(model, "model_fields"):
            errors.extend(_unknown_keys(field, payload, model.model_fields))
    return errors


def _unknown_keys(
    label: str,
    payload: dict[str, Any],
    fields: dict[str, Any],
) -> list[str]:
    valid = list(fields)
    errors = []
    for key in payload:
        if key not in fields:
            suggestion = _closest_choice(key, valid)
            hint = f" Did you mean '{suggestion}'?" if suggestion else ""
            errors.append(
                f"{label}: unknown field '{key}'. Valid fields: {', '.join(valid)}.{hint}"
            )
    return errors


def _append_choice_error(
    errors: list[str],
    field: str,
    value: object,
    choices: list[str],
) -> None:
    if value is not None and str(value) not in choices:
        errors.append(_choice_error(field, str(value), choices))


def _choice_error(field: str, value: str, choices: list[str]) -> str:
    suggestion = _closest_choice(value, choices)
    hint = f" Did you mean '{suggestion}'?" if suggestion else ""
    return f"{field}: unknown value '{value}'. Valid values: {', '.join(choices)}.{hint}"


def _closest_choice(value: str, choices: list[str]) -> str | None:
    direct = get_close_matches(value, choices, n=1)
    if direct:
        return direct[0]
    normalized = _normalize_choice(value)
    for choice in choices:
        if _normalize_choice(choice) == normalized:
            return choice
    normalized_matches = get_close_matches(
        normalized,
        [_normalize_choice(choice) for choice in choices],
        n=1,
    )
    if not normalized_matches:
        return None
    for choice in choices:
        if _normalize_choice(choice) == normalized_matches[0]:
            return choice
    return None


def _normalize_choice(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _print_choice_errors(errors: list[str]) -> None:
    if not errors:
        return
    console.print("[red]Invalid registry-backed config choices:[/red]")
    for error in dict.fromkeys(errors):
        console.print(f"  - {error}")


def _config_warnings(config: AlphaExperimentConfig) -> list[str]:
    warnings = []
    if config.risk.get("enabled") and int(config.risk.get("sims", 0)) < 250:
        warnings.append("risk.sims is low; use at least 250 for more stable diagnostics.")
    if config.approval_gates.get("require_holdout") and (
        config.holdout_range is None or config.holdout_range.start is None
    ):
        warnings.append(
            "approval_gates.require_holdout is true but holdout_range.start is missing."
        )
    if config.bucket_policy.method == "softmax" and config.bucket_policy.max_weight is None:
        warnings.append("softmax without max_weight can concentrate if one score dominates.")
    return warnings
