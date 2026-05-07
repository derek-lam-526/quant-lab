"""CLI commands for the `quantlab portfolio` subcommand group."""

from __future__ import annotations

import json
import logging
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

logger = logging.getLogger(__name__)
app = typer.Typer(rich_markup_mode="rich", no_args_is_help=True)
console = Console()


def _warn_missing_data(symbols: list[str], df, layer: str) -> None:
    present = (
        set(df["symbol"].unique().to_list())
        if not df.is_empty() and "symbol" in df.columns
        else set()
    )
    missing = [s for s in symbols if s not in present]
    if missing:
        console.print(
            "[yellow]Missing ingested data for:[/yellow] "
            f"{', '.join(missing)}\n"
            f"[dim]Run: quantlab data ingest --symbols {','.join(missing)} "
            f"--source yahoo --layer {layer}[/dim]"
        )


def _filter_sort_runs(
    runs: list[dict],
    query: str | None,
    sort_by: str,
    descending: bool,
    limit: int,
) -> list[dict]:
    if query:
        terms = [term.strip().lower() for term in query.split(",") if term.strip()]
        runs = [
            run
            for run in runs
            if all(term in " ".join(str(v).lower() for v in run.values()) for term in terms)
        ]

    sort_key = {
        "date": "run_id",
        "cagr": "cagr_pct",
        "sharpe": "sharpe",
        "drawdown": "max_drawdown_pct",
        "return": "total_return_pct",
    }.get(sort_by, "run_id")

    def key(run: dict) -> str | float:
        value = run.get(sort_key)
        if value is None:
            return -float("inf") if descending else float("inf")
        if isinstance(value, (int, float, str)):
            return value
        return str(value)

    return sorted(runs, key=key, reverse=descending)[:limit]


@app.command("backtest")
def backtest_cmd(
    symbols: Optional[str] = typer.Option(None, "--symbols", "-s",
        help="Comma-separated symbols, e.g. SPY,QQQ,BND"),
    universe: Optional[str] = typer.Option(None, "--universe", "-u",
        help="Universe name from configs/universes/"),
    model: str = typer.Option("equal_weight", "--model", "-m",
        help="Allocation model: equal_weight | fixed_weight | inverse_vol | min_variance | risk_parity | momentum | momentum_trend | multifactor | regime_aware"),
    weights: Optional[str] = typer.Option(None, "--weights", "-w",
        help="Fixed weights as JSON, e.g. '{\"SPY\":0.6,\"BND\":0.3,\"SGOV\":0.1}' (required for fixed_weight)"),
    factor_weights: Optional[str] = typer.Option(
        None,
        "--factor-weights",
        help="Factor weights JSON, factor_weights.json path, or saved factor run id for multifactor model",
    ),
    factor_weighting: str = typer.Option(
        "top_k",
        "--factor-weighting",
        help="Multifactor portfolio weighting: top_k|top_quantile|softmax|score_weighted",
    ),
    start: str = typer.Option("2015-01-01", "--start", help="Backtest start date"),
    end: Optional[str] = typer.Option(None, "--end", help="Backtest end date"),
    capital: float = typer.Option(100_000.0, "--capital", help="Initial capital"),
    rebalance: str = typer.Option("monthly", "--rebalance", "-r",
        help="Rebalance frequency: daily|weekly|monthly|quarterly|annual"),
    slippage: float = typer.Option(5.0, "--slippage", help="Slippage in basis points"),
    lookback: int = typer.Option(120, "--lookback", help="Allocation model lookback in bars"),
    benchmark: Optional[str] = typer.Option(
        None,
        "--benchmark",
        help="Benchmark symbol (defaults to universe benchmark, or SPY for custom symbols)",
    ),
    name: Optional[str] = typer.Option(None, "--name", help="Run name (auto-generated if omitted)"),
    no_report: bool = typer.Option(False, "--no-report", help="Skip HTML report generation"),
    layer: str = typer.Option("bronze", "--layer", help="Data lake layer to read from"),
) -> None:
    """
    Run a portfolio backtest.

    [bold]Examples:[/bold]
        quantlab portfolio backtest --universe core_etfs --model risk_parity
        quantlab portfolio backtest --symbols SPY,QQQ,BND,GLD --model inverse_vol --start 2015-01-01
        quantlab portfolio backtest --symbols SPY,BND,SGOV --model fixed_weight --weights '{"SPY":0.6,"BND":0.3,"SGOV":0.1}'
    """
    from quantlab.qdata.storage import DataStore
    from quantlab.qdata.universe import load_universe
    from quantlab.qdata.transforms import build_price_matrix
    from quantlab.portfolio_lab.allocations import (
        EqualWeightModel, FixedWeightModel, InverseVolatilityModel,
        MinVarianceModel, RiskParityModel, MomentumModel,
        TrendFilterModel, VolatilityTargetModel
    )
    from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
    from quantlab.portfolio_lab.report import generate_portfolio_report
    from quantlab.portfolio_lab.run_manager import save_run
    from quantlab.portfolio_lab.pipeline import RegimeAwareModel
    from quantlab.portfolio_lab.regime import RegimeDetector
    from quantlab.factor_lab.models import MultiFactorModel

    # ── Resolve symbols ───────────────────────────────────────────────────────
    if universe:
        u = load_universe(universe)
        sym_list = u.symbols
        benchmark_sym = (benchmark or u.benchmark).upper()
    elif symbols:
        sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()]
        benchmark_sym = (benchmark or "SPY").upper()
    else:
        console.print("[red]Error:[/red] Provide --symbols or --universe")
        raise typer.Exit(1)

    if benchmark_sym not in sym_list:
        sym_list_with_bench = list(dict.fromkeys(sym_list + [benchmark_sym]))
    else:
        sym_list_with_bench = sym_list

    # ── Load price data ───────────────────────────────────────────────────────
    store = DataStore()
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn(), console=console) as prog:
        t = prog.add_task("Loading price data...", total=None)
        df = store.read_bars(layer=layer, dataset="bars", symbols=sym_list_with_bench)
        if df.is_empty():
            console.print(f"[red]No data found in {layer}/bars.[/red]")
            console.print(
                f"[dim]Run: quantlab data ingest --symbols {','.join(sym_list_with_bench)} "
                f"--source yahoo --layer {layer}[/dim]"
            )
            raise typer.Exit(1)
        _warn_missing_data(sym_list_with_bench, df, layer)

        # Build wide price matrix using adjusted_close (fall back to close)
        price_col = "adjusted_close" if df["adjusted_close"].null_count() < len(df) * 0.5 else "close"
        price_matrix = build_price_matrix(df, price_col=price_col)
        prog.update(t, description=f"Loaded {len(price_matrix):,} bars ✓")

    # ── Build allocation model ────────────────────────────────────────────────
    def build_regime_aware() -> RegimeAwareModel:
        models = {
            "bull_quiet": MomentumModel(lookback=lookback),
            "bull_volatile": RiskParityModel(lookback=lookback),
            "bear_quiet": MinVarianceModel(lookback=lookback),
            "bear_volatile": InverseVolatilityModel(lookback=lookback),
            "normal": EqualWeightModel(),
        }
        detector = RegimeDetector(benchmark=benchmark_sym)
        return RegimeAwareModel(models, detector, default_model="normal")
        
    def build_multifactor() -> MultiFactorModel:
        # Default mix: 50% Momentum, 30% Low Vol, 20% Trend
        factors = {"momentum": 0.5, "low_vol": 0.3, "trend": 0.2}
        return MultiFactorModel(
            factors=factors,
            factor_weights=factor_weights,
            top_k=max(2, len(sym_list)//3),
            lookback=lookback,
            weighting=factor_weighting,
            benchmark=benchmark_sym if benchmark_sym in sym_list else None,
        )

    model_map = {
        "equal_weight": lambda: EqualWeightModel(),
        "inverse_vol": lambda: InverseVolatilityModel(lookback=lookback),
        "min_variance": lambda: MinVarianceModel(lookback=lookback),
        "risk_parity": lambda: RiskParityModel(lookback=lookback),
        "momentum": lambda: MomentumModel(lookback=lookback),
        "momentum_trend": lambda: TrendFilterModel(MomentumModel(lookback=lookback)),
        "risk_parity_voltarget": lambda: VolatilityTargetModel(RiskParityModel(lookback=lookback)),
        "regime_aware": build_regime_aware,
        "multifactor": build_multifactor,
    }

    if model == "fixed_weight":
        if not weights:
            console.print("[red]--weights JSON required for fixed_weight model.[/red]")
            raise typer.Exit(1)
        try:
            w_dict = json.loads(weights)
        except json.JSONDecodeError as e:
            console.print(f"[red]Invalid --weights JSON:[/red] {e}")
            raise typer.Exit(1)
        alloc_model = FixedWeightModel(w_dict)
    elif model in model_map:
        alloc_model = model_map[model]()
    else:
        console.print(f"[red]Unknown model:[/red] {model}")
        console.print(f"Available: {', '.join(list(model_map.keys()) + ['fixed_weight'])}")
        raise typer.Exit(1)

    # ── Run backtest ──────────────────────────────────────────────────────────
    run_name = name or f"{universe or 'custom'}_{model}"
    config = BacktestConfig(
        name=run_name,
        symbols=sym_list,
        start_date=start,
        end_date=end,
        initial_capital=capital,
        rebalance_frequency=rebalance,
        allocation_lookback=lookback,
        slippage_bps=slippage,
        benchmark=benchmark_sym,
        layer=layer,
        price_col=price_col,
    )

    backtester = PortfolioBacktester(price_matrix)
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), TimeElapsedColumn(), console=console) as prog:
        t = prog.add_task(f"Running backtest ({model})...", total=None)
        result = backtester.run(config, alloc_model)
        prog.update(t, description="Backtest complete ✓")

    # ── Print metrics ─────────────────────────────────────────────────────────
    m = result.metrics
    bm = m.get("benchmark", {})

    console.print()
    console.print(Panel(
        f"[bold cyan]{run_name}[/bold cyan]  [dim]({model})[/dim]\n"
        f"Period: {str(result.equity_curve['timestamp'].min())[:10]} → {str(result.equity_curve['timestamp'].max())[:10]}"
        f"  |  {len(result.rebalance_dates)} rebalances",
        border_style="cyan",
    ))

    table = Table(show_header=True, header_style="bold cyan", show_lines=False)
    table.add_column("Metric")
    table.add_column("Strategy", justify="right")
    table.add_column(f"Benchmark ({benchmark_sym})", justify="right")

    def _fmt_pct(v: float, positive_good: bool = True) -> str:
        col = "green" if (v > 0) == positive_good else "red"
        return f"[{col}]{v:+.2f}%[/{col}]"

    rows = [
        ("Total Return",    f"{m['total_return_pct']:+.1f}%",          f"{bm.get('total_return_pct',0):+.1f}%",   True),
        ("Ann. Return (CAGR)",f"{m['cagr_pct']:+.2f}%",                f"{bm.get('cagr_pct',0):+.2f}%",           True),
        ("Ann. Volatility", f"{m['annualised_vol_pct']:.2f}%",         f"{bm.get('annualised_vol_pct',0):.2f}%",  False),
        ("Sharpe Ratio",    f"{m['sharpe']:.3f}",                      f"{bm.get('sharpe',0):.3f}",               True),
        ("Sortino Ratio",   f"{m['sortino']:.3f}",                     f"{bm.get('sortino',0):.3f}",              True),
        ("Max Drawdown",    f"{m['max_drawdown_pct']:.1f}%",           f"{bm.get('max_drawdown_pct',0):.1f}%",    False),
        ("Calmar Ratio",    f"{m['calmar']:.3f}",                      f"{bm.get('calmar',0):.3f}",               True),
        ("Win Rate",        f"{m.get('win_rate_pct',0):.1f}%",         f"{bm.get('win_rate_pct',0):.1f}%",        True),
        ("Profit Factor",   f"{m.get('profit_factor',0):.2f}",         f"{bm.get('profit_factor',0):.2f}",        True),
        ("Best Day",        f"{m.get('best_day_pct',0):.2f}%",         f"{bm.get('best_day_pct',0):.2f}%",        True),
        ("Worst Day",       f"{m.get('worst_day_pct',0):.2f}%",        f"{bm.get('worst_day_pct',0):.2f}%",       False),
        ("Beta",            f"{m.get('beta',0):.2f}",                  "1.00",                                    False),
        ("Jensen's Alpha",  f"{m.get('alpha_pct',0):+.2f}%",           "0.00%",                                   True),
        ("Up Capture",      f"{m.get('up_capture_pct',0):.1f}%",       "100.0%",                                  True),
        ("Down Capture",    f"{m.get('down_capture_pct',0):.1f}%",     "100.0%",                                  False),
        ("VaR 95%",         f"{m['var_95_pct']:.2f}%",                 f"{bm.get('var_95_pct',0):.2f}%",          False),
    ]

    for metric, strat_val, bench_val, pos_good in rows:
        table.add_row(metric, strat_val, bench_val)

    console.print(table)

    # ── Save run ──────────────────────────────────────────────────────────────
    run_path = save_run(result)
    console.print(f"\n[dim]Run saved to:[/dim] [cyan]{run_path}[/cyan]")

    # ── HTML report ───────────────────────────────────────────────────────────
    if not no_report:
        report_path = run_path / "report.html"
        try:
            generate_portfolio_report(result, report_path)
            console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
            console.print(f"\n[dim]Open with:[/dim]  open {report_path}")
        except Exception as e:
            console.print(f"[yellow]Report generation failed:[/yellow] {e}")


@app.command("runs")
def list_runs_cmd(
    limit: int = typer.Option(50, "--limit", "-n", help="Maximum runs to show"),
    query: str | None = typer.Option(
        None,
        "--filter",
        "-f",
        help="Comma-separated filters across run id, model, symbols, benchmark",
    ),
    sort_by: str = typer.Option(
        "date",
        "--sort",
        help="date | cagr | sharpe | drawdown | return",
    ),
    ascending: bool = typer.Option(False, "--asc", help="Sort ascending"),
) -> None:
    """List all saved portfolio backtest runs."""
    from quantlab.portfolio_lab.run_manager import list_runs

    runs = _filter_sort_runs(list_runs(), query, sort_by, not ascending, limit)
    if not runs:
        console.print("[yellow]No portfolio runs found.[/yellow]")
        return

    table = Table(title="Saved Portfolio Runs", show_lines=False, header_style="bold cyan")
    table.add_column("Run ID", style="cyan", max_width=50)
    table.add_column("Model")
    table.add_column("Symbols", max_width=28)
    table.add_column("CAGR", justify="right")
    table.add_column("Sharpe", justify="right")
    table.add_column("Max DD", justify="right")
    table.add_column("Report", justify="center")

    for r in runs:
        cagr = r.get("cagr_pct") or 0
        sharpe = r.get("sharpe") or 0
        mdd = r.get("max_drawdown_pct") or 0
        table.add_row(
            r["run_id"][:50],
            str(r.get("model", "")),
            str(r.get("symbols", "")),
            f"[{'green' if cagr > 0 else 'red'}]{cagr:+.1f}%[/]",
            f"[{'green' if sharpe > 1 else 'yellow' if sharpe > 0 else 'red'}]{sharpe:.3f}[/]",
            f"[red]{mdd:.1f}%[/]",
            "yes" if r.get("has_report") else "no",
        )

    console.print(table)

    total_runs = len(list_runs())
    if total_runs > limit:
        console.print(
            f"[dim]Showing {len(runs)} of {total_runs} runs. "
            "Use `quantlab runs prune --lab portfolio --keep 20` to preview cleanup.[/dim]"
        )


@app.command("report")
def report_cmd(
    run: str = typer.Option(..., "--run", help="Portfolio run id, partial id, or run directory"),
    open_report: bool = typer.Option(False, "--open", help="Open the HTML report in a browser"),
) -> None:
    """Show the report path for a saved portfolio run."""
    import webbrowser

    from quantlab.portfolio_lab.run_manager import resolve_run_path

    run_path = resolve_run_path(run)
    report_path = run_path / "report.html"
    if not report_path.exists():
        console.print(f"[red]Report missing for portfolio run:[/red] {run_path}")
        raise typer.Exit(1)
    console.print(f"[dim]Report:[/dim] [cyan]{report_path}[/cyan]")
    console.print(f"[dim]Open with:[/dim]  open {report_path}")
    if open_report:
        webbrowser.open(report_path.resolve().as_uri())
