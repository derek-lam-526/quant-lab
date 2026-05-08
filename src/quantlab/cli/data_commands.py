"""CLI commands for the `quantlab data` subcommand group."""

from __future__ import annotations

import logging
from datetime import datetime

import polars as pl
import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from quantlab.qdata.query import DataQuery
from quantlab.qdata.schemas import DataSource, Timeframe
from quantlab.qdata.sources.alpaca import AlpacaDataSource
from quantlab.qdata.sources.yahoo import YahooDataSource
from quantlab.qdata.storage import DataStore
from quantlab.qdata.transforms import compute_returns, compute_sma
from quantlab.qdata.universe import list_universes, load_universe
from quantlab.qdata.validation import (
    compute_coverage,
    print_coverage_table,
    validate_bars,
)

logger = logging.getLogger(__name__)

app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


def _parse_symbols_csv(symbols: str) -> list[str]:
    return [s.strip().upper() for s in symbols.split(",") if s.strip()]


def _resolve_symbols_for_update(
    *,
    universe: str | None,
    symbols: str | None,
    all_universes: bool,
) -> tuple[list[str], str, str | None]:
    """Resolve update targets and a fallback start date when possible."""

    if universe:
        u = load_universe(universe)
        return u.symbols, f"universe '{universe}'", u.start_date
    if all_universes:
        names = list_universes()
        if not names:
            raise typer.BadParameter("no universe configs found for --all-universes")
        merged: list[str] = []
        start_dates: list[str] = []
        for name in names:
            u = load_universe(name)
            merged.extend(u.symbols)
            start_dates.append(u.start_date)
        deduped = list(dict.fromkeys(merged))
        fallback = min(start_dates) if start_dates else None
        return deduped, "all configured universes", fallback
    if symbols:
        return _parse_symbols_csv(symbols), "explicit symbol list", None
    return [], "existing stored symbols", None


def _group_update_starts(
    existing: pl.DataFrame,
    symbols: list[str],
    *,
    timeframe: Timeframe,
    since: str | None,
    fallback_start: str | None,
) -> tuple[dict[str, list[str]], list[str]]:
    """Group symbols by the start timestamp needed for an update request."""

    if since:
        return {since: symbols}, []

    starts: dict[str, list[str]] = {}
    missing: list[str] = []
    existing_map: dict[str, datetime] = {}
    if not existing.is_empty():
        grouped = (
            existing.group_by("symbol")
            .agg(pl.col("timestamp").max().alias("last_timestamp"))
            .to_dicts()
        )
        existing_map = {
            str(row["symbol"]): row["last_timestamp"]
            for row in grouped
            if row.get("last_timestamp") is not None
        }

    for symbol in symbols:
        if symbol in existing_map:
            last_ts = existing_map[symbol]
            start_key = (
                last_ts.strftime("%Y-%m-%d")
                if timeframe == Timeframe.DAY_1
                else last_ts.isoformat()
            )
        elif fallback_start:
            start_key = fallback_start
            missing.append(symbol)
        else:
            raise typer.BadParameter(
                f"symbol '{symbol}' has no stored history; provide --start or use --universe"
            )
        starts.setdefault(start_key, []).append(symbol)
    return starts, missing


@app.command("ingest")
def ingest(
    symbols: str | None = typer.Option(
        None,
        "--symbols",
        "-s",
        help=(
            "Comma-separated symbols, e.g. SPY,QQQ,BND. "
            "Use --universe instead to load from config."
        ),
    ),
    source: DataSource = typer.Option(
        DataSource.YAHOO,
        "--source",
        help="Data source: yahoo or alpaca",
    ),
    timeframe: Timeframe = typer.Option(
        Timeframe.DAY_1,
        "--timeframe",
        "-tf",
        help="Bar timeframe (e.g. 1d, 15m, 1h)",
    ),
    start: str = typer.Option(
        "2010-01-01",
        "--start",
        help="Start date (YYYY-MM-DD)",
    ),
    end: str | None = typer.Option(
        None,
        "--end",
        help="End date (YYYY-MM-DD), defaults to today",
    ),
    universe: str | None = typer.Option(
        None,
        "--universe",
        "-u",
        help="Load symbols from a universe config instead",
    ),
    skip_validation: bool = typer.Option(
        False,
        "--skip-validation",
        help="Skip data quality checks",
    ),
    layer: str = typer.Option(
        "bronze",
        "--layer",
        help="Target lake layer: bronze or silver",
    ),
) -> None:
    """
    Ingest market data into the local data lake.

    [bold]Examples:[/bold]
        quantlab data ingest --symbols SPY,QQQ,BND --source yahoo --start 2010-01-01
        quantlab data ingest --universe core_etfs --source yahoo
        quantlab data ingest --symbols SPY,AAPL --source alpaca --timeframe 15m --start 2024-01-01
    """
    # Resolve symbols
    if universe:
        try:
            u = load_universe(universe)
            sym_list = u.symbols
            if source == DataSource.YAHOO:
                start = start or u.start_date
        except FileNotFoundError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)
    else:
        if not symbols:
            console.print(
                "[red]Error:[/red] Provide either [bold]--symbols[/bold] "
                "or [bold]--universe[/bold].\n"
                "  Example: quantlab data ingest --universe core_etfs\n"
                "  Example: quantlab data ingest --symbols SPY,QQQ,BND"
            )
            raise typer.Exit(1)
        sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]

    if not sym_list:
        console.print("[red]Error:[/red] No symbols could be resolved.")
        raise typer.Exit(1)

    console.print(Panel(
        f"[bold cyan]Data Ingestion[/bold cyan]\n"
        f"Source: [yellow]{source.value}[/yellow]  |  "
        f"Timeframe: [yellow]{timeframe.value}[/yellow]  |  "
        f"Range: [yellow]{start}[/yellow] → [yellow]{end or 'today'}[/yellow]\n"
        f"Symbols ({len(sym_list)}): [green]{', '.join(sym_list)}[/green]",
        border_style="cyan",
    ))

    # Initialise source
    try:
        if source == DataSource.YAHOO:
            ds = YahooDataSource()
        else:
            ds = AlpacaDataSource()
    except Exception as e:
        console.print(f"[red]Failed to initialise data source:[/red] {e}")
        raise typer.Exit(1)

    store = DataStore()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        # Fetch
        task = progress.add_task("Fetching bars...", total=None)
        try:
            if timeframe == Timeframe.DAY_1:
                df = ds.fetch_daily_bars(sym_list, start, end)
            else:
                df = ds.fetch_intraday_bars(sym_list, timeframe, start, end)
        except Exception as e:
            console.print(f"[red]Fetch failed:[/red] {e}")
            raise typer.Exit(1)

        if df.is_empty():
            console.print("[yellow]Warning:[/yellow] No data returned.")
            raise typer.Exit(0)

        progress.update(task, description=f"Fetched [green]{len(df):,}[/green] bars")

        # Validate
        if not skip_validation:
            progress.update(task, description="Validating data quality...")
            df_clean, issues = validate_bars(df)
            if issues:
                console.print(f"[yellow]⚠  {len(issues)} data quality issue(s) found[/yellow]")
                for issue in issues[:5]:
                    icon = "🔴" if issue.severity == "error" else "🟡"
                    console.print(f"  {icon} [{issue.symbol}] {issue.description}")
                if len(issues) > 5:
                    console.print(f"  ... and {len(issues) - 5} more")
        else:
            df_clean = df

        # Compute returns for silver layer
        if layer == "silver" and timeframe == Timeframe.DAY_1:
            progress.update(task, description="Computing returns & SMAs...")
            df_clean = compute_returns(df_clean)
            df_clean = compute_sma(df_clean, windows=[20, 50, 200])

        # Store
        progress.update(task, description=f"Writing to {layer}/bars...")
        store.write_bars(df_clean, layer=layer, dataset="bars")

        progress.update(task, description="Done ✓", completed=True)

    # Coverage summary
    console.print()
    reports = compute_coverage(df_clean, source=source, timeframe=timeframe)
    print_coverage_table(reports)


@app.command("update")
def update_cmd(
    symbols: str | None = typer.Option(
        None,
        "--symbols",
        "-s",
        help="Comma-separated symbols to refresh. If omitted, uses existing stored symbols.",
    ),
    source: DataSource = typer.Option(
        DataSource.YAHOO,
        "--source",
        help="Data source: yahoo or alpaca",
    ),
    timeframe: Timeframe = typer.Option(
        Timeframe.DAY_1,
        "--timeframe",
        "-tf",
        help="Bar timeframe to refresh (e.g. 1d, 15m, 1h)",
    ),
    end: str | None = typer.Option(
        None,
        "--end",
        help="End date (YYYY-MM-DD), defaults to today",
    ),
    universe: str | None = typer.Option(
        None,
        "--universe",
        "-u",
        help="Refresh symbols from a universe config",
    ),
    all_universes: bool = typer.Option(
        False,
        "--all-universes",
        help="Refresh the union of every configured universe",
    ),
    start: str | None = typer.Option(
        None,
        "--start",
        help=(
            "Fallback start date for symbols with no stored history, "
            "or override all starts with --since"
        ),
    ),
    since: str | None = typer.Option(
        None,
        "--since",
        help="Force a common refresh start timestamp for all symbols",
    ),
    skip_validation: bool = typer.Option(
        False,
        "--skip-validation",
        help="Skip data quality checks",
    ),
    layer: str = typer.Option(
        "bronze",
        "--layer",
        help="Target lake layer to read from and write to",
    ),
) -> None:
    """Incrementally refresh stored market data from the latest available timestamp."""

    if universe and symbols:
        console.print("[red]Error:[/red] Use either --universe or --symbols for update, not both.")
        raise typer.Exit(1)

    resolved, target_label, fallback_start = _resolve_symbols_for_update(
        universe=universe,
        symbols=symbols,
        all_universes=all_universes,
    )
    fallback_start = start or fallback_start

    try:
        if source == DataSource.YAHOO:
            ds = YahooDataSource()
        else:
            ds = AlpacaDataSource()
    except Exception as e:
        console.print(f"[red]Failed to initialise data source:[/red] {e}")
        raise typer.Exit(1)

    store = DataStore()
    existing = store.read_bars(
        layer=layer,
        dataset="bars",
        symbols=resolved or None,
        source=source.value,
    )
    if not existing.is_empty():
        existing = existing.filter(pl.col("timeframe") == timeframe.value)

    if not resolved:
        if existing.is_empty():
            console.print(
                "[red]No stored symbols found to update.[/red]\n"
                "[dim]Use --universe, --symbols, or ingest data first.[/dim]"
            )
            raise typer.Exit(1)
        resolved = existing["symbol"].unique().to_list()

    if not resolved:
        console.print("[red]No symbols resolved for update.[/red]")
        raise typer.Exit(1)

    grouped_starts, missing_symbols = _group_update_starts(
        existing,
        resolved,
        timeframe=timeframe,
        since=since,
        fallback_start=fallback_start,
    )
    batch_count = sum(len(batch) for batch in grouped_starts.values())
    if batch_count == 0:
        console.print("[yellow]Nothing to update.[/yellow]")
        raise typer.Exit(0)

    console.print(
        Panel(
            f"[bold cyan]Data Update[/bold cyan]\n"
            f"Targets: [green]{len(resolved)}[/green] from [yellow]{target_label}[/yellow]\n"
            f"Source: [yellow]{source.value}[/yellow]  |  "
            f"Timeframe: [yellow]{timeframe.value}[/yellow]  |  "
            f"Batches: [green]{len(grouped_starts)}[/green]  |  "
            f"End: [yellow]{end or 'today'}[/yellow]",
            border_style="cyan",
        )
    )
    if missing_symbols:
        console.print(
            "[yellow]No stored history for:[/yellow] "
            f"{', '.join(missing_symbols)}\n"
            f"[dim]Using fallback start {fallback_start} for those symbols.[/dim]"
        )

    fetched_batches: list[pl.DataFrame] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Refreshing bars...", total=None)
        for batch_start, batch_symbols in sorted(grouped_starts.items()):
            progress.update(
                task,
                description=(
                    f"Fetching {len(batch_symbols)} symbol(s) from {batch_start}..."
                ),
            )
            if timeframe == Timeframe.DAY_1:
                batch_df = ds.fetch_daily_bars(batch_symbols, batch_start, end)
            else:
                batch_df = ds.fetch_intraday_bars(
                    batch_symbols,
                    timeframe,
                    batch_start,
                    end,
                )
            if not batch_df.is_empty():
                fetched_batches.append(batch_df)

        if not fetched_batches:
            console.print(
                "[yellow]Data source returned no new data "
                "for the requested update.[/yellow]"
            )
            raise typer.Exit(0)

        df = pl.concat(fetched_batches, how="vertical")
        progress.update(task, description=f"Fetched [green]{len(df):,}[/green] bars")

        if not skip_validation:
            progress.update(task, description="Validating data quality...")
            df_clean, issues = validate_bars(df)
            if issues:
                console.print(f"[yellow]⚠  {len(issues)} data quality issue(s) found[/yellow]")
                for issue in issues[:5]:
                    icon = "🔴" if issue.severity == "error" else "🟡"
                    console.print(f"  {icon} [{issue.symbol}] {issue.description}")
                if len(issues) > 5:
                    console.print(f"  ... and {len(issues) - 5} more")
        else:
            df_clean = df

        if layer == "silver" and timeframe == Timeframe.DAY_1:
            progress.update(task, description="Computing returns & SMAs...")
            df_clean = compute_returns(df_clean)
            df_clean = compute_sma(df_clean, windows=[20, 50, 200])

        progress.update(task, description=f"Writing refreshed data to {layer}/bars...")
        store.write_bars(df_clean, layer=layer, dataset="bars")
        progress.update(task, description="Done ✓", completed=True)

    console.print()
    reports = compute_coverage(df_clean, source=source, timeframe=timeframe)
    print_coverage_table(reports)


@app.command("validate")
def validate_cmd(
    universe: str | None = typer.Option(None, "--universe", "-u"),
    symbols: str | None = typer.Option(None, "--symbols", "-s"),
    layer: str = typer.Option("bronze", "--layer"),
) -> None:
    """Run data quality checks on stored bars."""
    store = DataStore()

    sym_list = None
    if universe:
        u = load_universe(universe)
        sym_list = u.symbols
    elif symbols:
        sym_list = [s.strip().upper() for s in symbols.split(",")]

    df = store.read_bars(layer=layer, dataset="bars", symbols=sym_list)

    if df.is_empty():
        console.print("[yellow]No data found in store.[/yellow]")
        raise typer.Exit(0)

    console.print(f"[cyan]Validating {len(df):,} bars...[/cyan]")
    df_clean, issues = validate_bars(df)

    if not issues:
        console.print("[green]✓ No data quality issues found.[/green]")
    else:
        errors = [i for i in issues if i.severity == "error"]
        warns = [i for i in issues if i.severity == "warning"]
        console.print(
            f"[red]{len(errors)} error(s)[/red]  [yellow]{len(warns)} warning(s)[/yellow]"
        )
        for issue in issues:
            icon = "🔴" if issue.severity == "error" else "🟡"
            console.print(f"  {icon} [{issue.symbol}] {issue.issue_type}: {issue.description}")


@app.command("coverage")
def coverage(
    universe: str | None = typer.Option(None, "--universe", "-u"),
    symbols: str | None = typer.Option(None, "--symbols", "-s"),
    layer: str = typer.Option("bronze", "--layer"),
    timeframe: Timeframe = typer.Option(Timeframe.DAY_1, "--timeframe"),
) -> None:
    """Show data coverage summary for stored symbols."""

    store = DataStore()

    sym_list = None
    if universe:
        u = load_universe(universe)
        sym_list = u.symbols
    elif symbols:
        sym_list = [s.strip().upper() for s in symbols.split(",")]

    # Read directly from parquet store — works for any layer without needing DuckDB views
    df = store.read_bars(layer=layer, dataset="bars", symbols=sym_list)

    if df.is_empty():
        console.print(
            f"[yellow]No data found in layer=[bold]{layer}[/bold].[/yellow]\n"
            "[dim]Run: quantlab data ingest --universe "
            f"{universe or 'core_etfs'} --source yahoo[/dim]"
        )
        return

    # Build a fast summary via groupby instead of DuckDB
    summary = (
        df.group_by(["symbol", "source", "timeframe"])
        .agg([
            pl.col("timestamp").min().alias("first_bar"),
            pl.col("timestamp").max().alias("last_bar"),
            pl.len().alias("total_bars"),
        ])
        .sort(["symbol", "timeframe", "source"])
    )

    table = Table(title=f"Data Coverage  [dim](layer: {layer})[/dim]", show_lines=True)
    table.add_column("Symbol", style="cyan bold")
    table.add_column("Source")
    table.add_column("TF")
    table.add_column("First Bar")
    table.add_column("Last Bar")
    table.add_column("Bars", justify="right")

    for row in summary.to_dicts():
        table.add_row(
            row["symbol"],
            row["source"],
            row["timeframe"],
            str(row["first_bar"])[:10] if row["first_bar"] else "—",
            str(row["last_bar"])[:10] if row["last_bar"] else "—",
            f"{row['total_bars']:,}",
        )

    console.print(table)


@app.command("query")
def query_cmd(
    sql: str = typer.Argument(..., help="SQL query to run against the data lake"),
    limit: int = typer.Option(20, "--limit", "-n", help="Max rows to display"),
) -> None:
    """
    Run a SQL query directly against the data lake.

    [bold]Examples:[/bold]
        quantlab data query "SELECT symbol, COUNT(*) as bars FROM silver_bars GROUP BY symbol"
        quantlab data query "SELECT * FROM silver_bars WHERE symbol='SPY' LIMIT 5"
    """
    dq = DataQuery()
    try:
        result = dq.query(sql)
    except Exception as e:
        console.print(f"[red]Query failed:[/red] {e}")
        raise typer.Exit(1)

    if result.is_empty():
        console.print("[yellow]Query returned 0 rows.[/yellow]")
        return

    display = result.head(limit)
    table = Table(show_lines=False, header_style="bold cyan")
    for col in display.columns:
        table.add_column(col)
    for row in display.to_dicts():
        table.add_row(*[str(v) if v is not None else "—" for v in row.values()])

    console.print(table)
    if len(result) > limit:
        console.print(f"[dim]... {len(result) - limit} more rows (use --limit to show more)[/dim]")


@app.command("universes")
def list_universes_cmd() -> None:
    """List all available universe configurations."""
    names = list_universes()
    if not names:
        console.print("[yellow]No universe configs found in configs/universes/[/yellow]")
        console.print("[dim]Create one with: configs/universes/my_universe.yaml[/dim]")
        return

    table = Table(title="Available Universes", show_lines=False)
    table.add_column("Name", style="cyan bold")
    table.add_column("Symbols")
    table.add_column("Benchmark")
    table.add_column("Start")

    for name in names:
        try:
            u = load_universe(name)
            table.add_row(
                name,
                ", ".join(u.symbols[:6]) + ("..." if len(u.symbols) > 6 else ""),
                u.benchmark,
                u.start_date,
            )
        except Exception:
            table.add_row(name, "[red]parse error[/red]", "", "")

    console.print(table)
