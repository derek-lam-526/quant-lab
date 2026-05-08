"""Static HTML reporting for alpha experiment dossiers."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from quantlab.portfolio_lab.metrics import drawdown_series
from quantlab.reports.html import PLOTLY_CDN, format_num, format_pct, style_figure, table_html


def generate_alpha_report(run_path: Path) -> Path:
    """Generate a compact alpha experiment report from saved artifacts."""

    run_path = Path(run_path)
    metadata = json.loads((run_path / "metadata.json").read_text(encoding="utf-8"))
    approval = json.loads((run_path / "approval.json").read_text(encoding="utf-8"))
    summary = (
        pl.read_parquet(run_path / "summary.parquet")
        if (run_path / "summary.parquet").exists()
        else pl.DataFrame()
    )
    leaderboard = (
        pl.read_parquet(run_path / "leaderboard.parquet")
        if (run_path / "leaderboard.parquet").exists()
        else pl.DataFrame()
    )
    data_quality = (
        pl.read_parquet(run_path / "data_quality.parquet")
        if (run_path / "data_quality.parquet").exists()
        else pl.DataFrame()
    )
    config = metadata.get("config", {})
    artifacts = metadata.get("artifacts", {})
    portfolio_artifacts = _load_portfolio_artifacts(artifacts)
    alpha_diagnostics = _load_alpha_diagnostics(run_path)
    data_quality_table = _frame_table(
        data_quality,
        ["symbol", "status", "total_bars", "adjusted_close_coverage", "benchmark_overlap"],
    )
    leaderboard_table = _frame_table(
        leaderboard,
        ["factor", "horizon", "icir", "cost_adjusted_spread_sharpe", "turnover"],
    )
    artifact_table = table_html(
        [{"name": k, "path": v} for k, v in artifacts.items()],
        [("name", "Name"), ("path", "Path")],
    )
    equity_chart = _equity_drawdown_chart(
        portfolio_artifacts.get("equity_curve", pl.DataFrame()),
        benchmark=str(config.get("benchmark") or "Benchmark"),
        holdout_start=(config.get("holdout_range") or {}).get("start"),
    )
    weights_chart = _weights_turnover_chart(
        portfolio_artifacts.get("weights", pl.DataFrame()),
        portfolio_artifacts.get("turnover_history", pl.DataFrame()),
    )
    factor_weight_section = _factor_weight_section(
        alpha_diagnostics.get("factor_weights", pl.DataFrame())
    )
    composite_score_chart = _composite_score_chart(
        alpha_diagnostics.get("composite_scores", pl.DataFrame()),
        alpha_diagnostics.get("rebalance_buckets", pl.DataFrame()),
    )
    selected_score_heatmap = _selected_score_heatmap(
        alpha_diagnostics.get("rebalance_buckets", pl.DataFrame())
    )
    latest_score_table = _latest_score_table(
        alpha_diagnostics.get("factor_scores", pl.DataFrame()),
        alpha_diagnostics.get("rebalance_buckets", pl.DataFrame()),
        alpha_diagnostics.get("factor_weights", pl.DataFrame()),
    )
    investigation_tables = _investigation_tables(
        portfolio_artifacts.get("equity_curve", pl.DataFrame()),
        portfolio_artifacts.get("weights", pl.DataFrame()),
        portfolio_artifacts.get("turnover_history", pl.DataFrame()),
        run_path.name,
    )
    reproduce_command = f"quantlab alpha run --config {metadata.get('config_path', 'alpha.yaml')}"

    metric_cards = ""
    if not summary.is_empty():
        row = summary.row(0, named=True)
        metric_cards = "".join(
            [
                _card("Sharpe", format_num(row.get("sharpe"), 3)),
                _card("CAGR", format_pct(row.get("cagr_pct"), 2)),
                _card("Max Drawdown", format_pct(row.get("max_drawdown_pct"), 2), "negative"),
                _card("Holdout Sharpe", format_num(row.get("holdout_sharpe"), 3)),
                _card(
                    "Approval",
                    "PASS" if approval.get("passed") else "FAIL",
                    "positive" if approval.get("passed") else "negative",
                ),
            ]
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Alpha Experiment: {metadata.get("name", run_path.name)}</title>
<script src="{PLOTLY_CDN}"></script>
<style>
  :root {{
    --bg:#f5f7f9; --surface:#fff; --ink:#18212b; --muted:#667085;
    --border:#d7dee8; --green:#067647; --red:#b42318;
  }}
  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--bg); color:var(--ink);
    font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  }}
  main {{ max-width:1400px; margin:0 auto; padding:28px; }}
  h1 {{ margin:0; font-size:28px; letter-spacing:0; }}
  h2 {{ margin:0 0 12px; font-size:17px; }}
  section,.metric {{
    background:var(--surface); border:1px solid var(--border); border-radius:8px;
  }}
  section {{ padding:16px; margin:16px 0; }}
  .subtitle,.muted {{ color:var(--muted); font-size:14px; }}
  .grid {{ display:grid; gap:14px; }}
  .metrics {{ grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); margin-top:18px; }}
  .two {{ grid-template-columns:repeat(2,minmax(0,1fr)); }}
  .metric {{ padding:14px; }}
  .metric-label {{ color:var(--muted); font-size:12px; text-transform:uppercase; }}
  .metric-value {{ font-size:21px; font-weight:700; margin-top:6px; }}
  .positive {{ color:var(--green); }} .negative {{ color:var(--red); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; table-layout:fixed; }}
  th,td {{
    padding:8px 9px; border-bottom:1px solid var(--border);
    text-align:left; overflow-wrap:anywhere;
  }}
  th {{ color:var(--muted); background:#f8fafc; }}
  .scroll {{ max-height:420px; overflow:auto; border:1px solid var(--border); border-radius:8px; }}
  .chart {{ min-height:360px; }}
  .empty {{ color:var(--muted); margin:0; }}
  code {{ background:#eef2f6; border-radius:4px; padding:2px 5px; }}
  @media (max-width:900px) {{ main {{ padding:16px; }} .two {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<main>
  <header>
    <h1>Alpha Experiment: {metadata.get("name", run_path.name)}</h1>
    <div class="subtitle">Universe: {config.get("universe", "")} | Run: {run_path.name}</div>
    <p>{config.get("hypothesis", "")}</p>
  </header>
  <div class="grid metrics">{metric_cards}</div>
  <section><h2>Approval Gates</h2><div class="scroll">{_approval_table(approval)}</div></section>
  <section><h2>Equity And Drawdown</h2><div class="chart">{equity_chart}</div></section>
  <section><h2>Portfolio Weights Through Time</h2><div class="chart">{weights_chart}</div></section>
  <section><h2>Factor Weights And Drivers</h2>{factor_weight_section}</section>
  <section><h2>Composite Scores Over Time</h2>
    <div class="chart">{composite_score_chart}</div>
  </section>
  <section><h2>Selected Score Heatmap</h2>
    <div class="chart">{selected_score_heatmap}</div>
  </section>
  <section><h2>Factor Score Drilldown</h2><div class="scroll">{latest_score_table}</div></section>
  <section><h2>Investigation Tables</h2>{investigation_tables}</section>
  <div class="grid two">
    <section><h2>Data Readiness</h2><div class="scroll">{data_quality_table}</div></section>
    <section><h2>Factor Leaderboard</h2><div class="scroll">{leaderboard_table}</div></section>
  </div>
  <section><h2>Artifacts</h2><div class="scroll">{artifact_table}</div></section>
  <section><h2>Reproduce</h2><code>{reproduce_command}</code></section>
</main>
</body>
</html>
"""
    out = run_path / "report.html"
    out.write_text(html, encoding="utf-8")
    return out


def _card(label: str, value: str, cls: str = "") -> str:
    return (
        f"<div class='metric'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value {cls}'>{value}</div></div>"
    )


def _approval_table(approval: dict) -> str:
    rows = approval.get("checks", [])
    return table_html(
        rows,
        [
            ("name", "Gate"),
            ("passed", "Passed"),
            ("actual", "Actual"),
            ("threshold", "Threshold"),
            ("message", "Message"),
        ],
    )


def _load_portfolio_artifacts(artifacts: dict[str, Any]) -> dict[str, pl.DataFrame]:
    portfolio_run = artifacts.get("portfolio_run")
    if not portfolio_run:
        return {}
    run_path = Path(str(portfolio_run))
    files = {
        "equity_curve": "equity_curve.parquet",
        "weights": "weights.parquet",
        "turnover_history": "turnover_history.parquet",
    }
    loaded = {}
    for key, filename in files.items():
        path = run_path / filename
        if path.exists():
            loaded[key] = pl.read_parquet(path)
    return loaded


def _load_alpha_diagnostics(run_path: Path) -> dict[str, pl.DataFrame]:
    files = {
        "factor_weights": "factor_weights.parquet",
        "factor_scores": "factor_scores.parquet",
        "composite_scores": "composite_scores.parquet",
        "rebalance_buckets": "rebalance_buckets.parquet",
    }
    loaded = {}
    for key, filename in files.items():
        path = run_path / filename
        if path.exists():
            loaded[key] = pl.read_parquet(path)
    return loaded


def _factor_weight_section(factor_weights: pl.DataFrame) -> str:
    if factor_weights.is_empty() or not {"factor", "selected_weight"}.issubset(
        factor_weights.columns
    ):
        return _unavailable("Factor weight diagnostics unavailable.")
    chart = _factor_weight_chart(factor_weights)
    table = _factor_weight_table(factor_weights)
    return f"<div class='chart'>{chart}</div><div class='scroll'>{table}</div>"


def _factor_weight_chart(factor_weights: pl.DataFrame) -> str:
    data = (
        factor_weights.select(["factor", "selected_weight"])
        .with_columns(pl.col("selected_weight").fill_null(0.0))
        .sort("selected_weight", descending=True)
        .head(25)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=data["factor"].to_list(),
            y=(data["selected_weight"] * 100).to_list(),
            marker_color="#155eef",
            hovertemplate="%{x}<br>Weight: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(xaxis_tickangle=-35)
    style_figure(fig, height=420)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="alpha-factor-weights")


def _factor_weight_table(factor_weights: pl.DataFrame) -> str:
    wanted = [
        "factor",
        "selected_weight",
        "robust_score",
        "component_icir",
        "component_spread_sharpe",
        "component_turnover_penalty",
        "formula",
        "lookback",
        "requires_benchmark",
    ]
    selected = [col for col in wanted if col in factor_weights.columns]
    rows = []
    for row in (
        factor_weights.select(selected)
        .sort("selected_weight", descending=True)
        .head(50)
        .to_dicts()
    ):
        rows.append(
            {
                key: _format_report_value(value, pct=key == "selected_weight")
                for key, value in row.items()
            }
        )
    return table_html(
        rows,
        [(col, col.replace("_", " ").title()) for col in selected],
        empty="No factor weights",
    )


def _equity_drawdown_chart(
    equity: pl.DataFrame,
    *,
    benchmark: str,
    holdout_start: str | None,
) -> str:
    if equity.is_empty() or not {"timestamp", "portfolio_value", "benchmark_value"}.issubset(
        equity.columns
    ):
        return _unavailable("Portfolio chart artifacts unavailable.")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.055,
        subplot_titles=("Equity Curve", "Drawdown"),
    )
    x = equity["timestamp"].to_list()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=equity["portfolio_value"].to_list(),
            name="Strategy",
            line=dict(color="#155eef", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=equity["benchmark_value"].to_list(),
            name=benchmark,
            line=dict(color="#667085", width=1.4, dash="dash"),
        ),
        row=1,
        col=1,
    )
    strategy_dd = drawdown_series(equity["portfolio_value"]) * 100
    benchmark_dd = drawdown_series(equity["benchmark_value"]) * 100
    fig.add_trace(
        go.Scatter(
            x=x,
            y=strategy_dd.to_list(),
            name="Strategy Drawdown",
            line=dict(color="#b42318", width=1),
            fill="tozeroy",
            fillcolor="rgba(180,35,24,.16)",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=benchmark_dd.to_list(),
            name="Benchmark Drawdown",
            line=dict(color="#667085", width=1, dash="dash"),
        ),
        row=2,
        col=1,
    )
    if holdout_start:
        holdout_marker = _parse_chart_datetime(holdout_start)
        fig.add_shape(
            type="line",
            x0=holdout_marker,
            x1=holdout_marker,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color="#7a5af8", dash="dot"),
        )
        fig.add_annotation(
            x=holdout_marker,
            y=1,
            xref="x",
            yref="paper",
            text="Holdout",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            font=dict(color="#7a5af8", size=11),
        )
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    style_figure(fig, height=600)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="alpha-equity")


def _weights_turnover_chart(weights: pl.DataFrame, turnover: pl.DataFrame) -> str:
    if weights.is_empty() or not {"timestamp", "symbol", "weight"}.issubset(weights.columns):
        return _unavailable("Portfolio chart artifacts unavailable.")
    grouped = _group_weight_history(weights)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.06,
        subplot_titles=("Realized Weights", "Rebalance Turnover"),
    )
    palette = [
        "#155eef",
        "#067647",
        "#b54708",
        "#7a5af8",
        "#b42318",
        "#0086c9",
        "#039855",
        "#dc6803",
        "#6941c6",
        "#475467",
    ]
    for idx, symbol in enumerate(sorted(grouped["symbol"].unique().to_list())):
        sym_wt = grouped.filter(pl.col("symbol") == symbol).sort("timestamp")
        fig.add_trace(
            go.Scatter(
                x=sym_wt["timestamp"].to_list(),
                y=(sym_wt["weight"] * 100).to_list(),
                name=symbol,
                stackgroup="one",
                line=dict(color=palette[idx % len(palette)], width=0.5),
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )
    if not turnover.is_empty() and {"timestamp", "turnover"}.issubset(turnover.columns):
        turnover_plot = turnover.filter(pl.col("turnover") > 1e-12)
        fig.add_trace(
            go.Bar(
                x=turnover_plot["timestamp"].to_list(),
                y=(turnover_plot["turnover"] * 100).to_list(),
                name="Turnover",
                marker_color="#b54708",
                hovertemplate="%{x|%Y-%m-%d}<br>Turnover: %{y:.2f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(ticksuffix="%", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    style_figure(fig, height=660)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="alpha-weights")


def _parse_chart_datetime(value: str) -> datetime | str:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return value


def _composite_score_chart(composite: pl.DataFrame, buckets: pl.DataFrame) -> str:
    required = {"timestamp", "symbol", "composite_score"}
    if composite.is_empty() or not required.issubset(composite.columns):
        return _unavailable("Composite score diagnostics unavailable.")
    symbols = _score_chart_symbols(composite, buckets, limit=10)
    if not symbols:
        return _unavailable("Composite score diagnostics unavailable.")
    fig = go.Figure()
    palette = [
        "#155eef",
        "#067647",
        "#b54708",
        "#7a5af8",
        "#b42318",
        "#0086c9",
        "#039855",
        "#dc6803",
        "#6941c6",
        "#475467",
    ]
    for idx, symbol in enumerate(symbols):
        symbol_scores = (
            composite.filter(pl.col("symbol") == symbol)
            .sort("timestamp")
            .with_columns(pl.col("composite_score").replace([float("inf"), -float("inf")], None))
        )
        custom = (
            symbol_scores["rank"].to_list()
            if "rank" in symbol_scores.columns
            else [None] * symbol_scores.height
        )
        fig.add_trace(
            go.Scatter(
                x=symbol_scores["timestamp"].to_list(),
                y=_finite_plot_values(symbol_scores["composite_score"].to_list()),
                customdata=custom,
                name=symbol,
                mode="lines",
                line=dict(color=palette[idx % len(palette)], width=1.5),
                hovertemplate=(
                    "%{x|%Y-%m-%d}<br>Score: %{y:.4f}<br>"
                    "Rank: %{customdata}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    style_figure(fig, height=480)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="alpha-composite")


def _selected_score_heatmap(buckets: pl.DataFrame) -> str:
    required = {"timestamp", "symbol", "score", "selected"}
    if buckets.is_empty() or not required.issubset(buckets.columns):
        return _unavailable("Selected score diagnostics unavailable.")
    selected = buckets.filter(pl.col("selected"))
    if selected.is_empty():
        return _unavailable("Selected score diagnostics unavailable.")
    symbols = (
        selected.group_by("symbol")
        .agg(
            pl.len().alias("selected_count"),
            pl.col("final_weight").abs().mean().alias("avg_abs_weight")
            if "final_weight" in selected.columns
            else pl.lit(0.0).alias("avg_abs_weight"),
        )
        .sort(["selected_count", "avg_abs_weight"], descending=True)
        .head(15)["symbol"]
        .to_list()
    )
    plot_data = selected.filter(pl.col("symbol").is_in(symbols))
    dates = [
        str(item)[:10]
        for item in plot_data.select("timestamp").unique().sort("timestamp")["timestamp"].to_list()
    ]
    z_rows = []
    for symbol in symbols:
        by_date = {
            str(row["timestamp"])[:10]: row["score"]
            for row in plot_data.filter(pl.col("symbol") == symbol).to_dicts()
        }
        z_rows.append([_finite_or_none(by_date.get(date)) for date in dates])
    fig = go.Figure(
        data=go.Heatmap(
            x=dates,
            y=symbols,
            z=z_rows,
            colorscale="RdBu",
            reversescale=True,
            colorbar=dict(title="Score"),
            hovertemplate="%{x}<br>%{y}<br>Score: %{z:.4f}<extra></extra>",
        )
    )
    style_figure(fig, height=max(420, 34 * len(symbols)))
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="alpha-score-heatmap")


def _latest_score_table(
    factor_scores: pl.DataFrame,
    buckets: pl.DataFrame,
    factor_weights: pl.DataFrame,
) -> str:
    required_bucket = {"timestamp", "symbol", "score", "rank", "selected", "final_weight"}
    if buckets.is_empty() or not required_bucket.issubset(buckets.columns):
        return _unavailable("Factor score drilldown unavailable.")
    latest_ts = buckets["timestamp"].max()
    latest = (
        buckets.filter((pl.col("timestamp") == latest_ts) & pl.col("selected"))
        .sort("rank")
        .head(25)
    )
    if latest.is_empty():
        return _unavailable("Factor score drilldown unavailable.")
    selected_symbols = latest["symbol"].to_list()
    top_factors = _top_weighted_factors(factor_weights, limit=8)
    factor_lookup: dict[tuple[str, str], Any] = {}
    if (
        not factor_scores.is_empty()
        and {"timestamp", "symbol", "factor", "score"}.issubset(factor_scores.columns)
        and top_factors
    ):
        same_date = factor_scores.filter(
            (pl.col("timestamp") == latest_ts)
            & pl.col("symbol").is_in(selected_symbols)
            & pl.col("factor").is_in(top_factors)
        )
        factor_lookup = {
            (str(row["symbol"]), str(row["factor"])): row["score"]
            for row in same_date.to_dicts()
        }
    rows = []
    for row in latest.to_dicts():
        out = {
            "symbol": row["symbol"],
            "rank": row["rank"],
            "composite": format_num(row.get("score"), 4),
            "final_weight": format_pct(float(row.get("final_weight") or 0.0) * 100, 2),
        }
        for factor in top_factors:
            out[factor] = format_num(factor_lookup.get((str(row["symbol"]), factor)), 4)
        rows.append(out)
    columns = [
        ("symbol", "Symbol"),
        ("rank", "Rank"),
        ("composite", "Composite"),
        ("final_weight", "Final Weight"),
        *[(factor, factor) for factor in top_factors],
    ]
    return table_html(rows, columns, empty="No latest selected score rows")


def _group_weight_history(weights: pl.DataFrame, max_symbols: int = 15) -> pl.DataFrame:
    importance = (
        weights.with_columns(pl.col("weight").abs().alias("_abs_weight"))
        .group_by("symbol")
        .agg(
            pl.col("_abs_weight").mean().alias("avg_abs_weight"),
            pl.col("_abs_weight").max().alias("max_abs_weight"),
        )
        .sort(["avg_abs_weight", "max_abs_weight"], descending=True)
    )
    symbols = importance["symbol"].head(max_symbols).to_list()
    if len(importance) <= max_symbols:
        return weights
    top = weights.filter(pl.col("symbol").is_in(symbols))
    other = (
        weights.filter(~pl.col("symbol").is_in(symbols))
        .group_by("timestamp")
        .agg(pl.col("weight").sum().alias("weight"))
        .with_columns(pl.lit("Other").alias("symbol"))
        .select(["timestamp", "symbol", "weight"])
    )
    return pl.concat([top.select(["timestamp", "symbol", "weight"]), other])


def _investigation_tables(
    equity: pl.DataFrame,
    weights: pl.DataFrame,
    turnover: pl.DataFrame,
    run_id: str,
) -> str:
    return (
        "<div class='grid two'>"
        f"<div><h2>Largest Drawdowns</h2><div class='scroll'>{_drawdown_rows(equity)}</div></div>"
        f"<div><h2>Biggest Rebalances</h2><div class='scroll'>"
        f"{_turnover_rows(turnover, run_id)}</div></div>"
        f"<div><h2>Persistent Holdings</h2><div class='scroll'>"
        f"{_persistent_holdings(weights)}</div></div>"
        "</div>"
    )


def _drawdown_rows(equity: pl.DataFrame) -> str:
    if equity.is_empty() or not {"timestamp", "portfolio_value"}.issubset(equity.columns):
        return table_html([], [("date", "Date"), ("drawdown", "Drawdown")], empty="No equity rows")
    dd = drawdown_series(equity["portfolio_value"]) * 100
    rows = (
        equity.select("timestamp")
        .with_columns(pl.Series("drawdown", dd))
        .sort("drawdown")
        .head(10)
    )
    return table_html(
        [
            {"date": str(row["timestamp"])[:10], "drawdown": format_pct(row["drawdown"], 2)}
            for row in rows.to_dicts()
        ],
        [("date", "Date"), ("drawdown", "Drawdown")],
    )


def _turnover_rows(turnover: pl.DataFrame, run_id: str) -> str:
    if turnover.is_empty() or not {"timestamp", "turnover"}.issubset(turnover.columns):
        return table_html(
            [],
            [("date", "Date"), ("turnover", "Turnover")],
            empty="No turnover rows",
        )
    rows = turnover.sort("turnover", descending=True).head(10).to_dicts()
    return table_html(
        [
            {
                "date": str(row["timestamp"])[:10],
                "turnover": format_pct(float(row["turnover"]) * 100, 2),
                "inspect": (
                    f"quantlab alpha inspect --run {run_id} --view bucket "
                    f"--date {str(row['timestamp'])[:10]}"
                ),
            }
            for row in rows
        ],
        [("date", "Date"), ("turnover", "Turnover"), ("inspect", "Inspect Command")],
    )


def _persistent_holdings(weights: pl.DataFrame) -> str:
    if weights.is_empty() or not {"symbol", "weight"}.issubset(weights.columns):
        return table_html(
            [],
            [("symbol", "Symbol"), ("held", "Time Held"), ("avg", "Avg Weight")],
            empty="No weight rows",
        )
    rows = (
        weights.group_by("symbol")
        .agg(
            (pl.col("weight").abs() > 0.0001).mean().alias("time_held"),
            pl.col("weight").mean().alias("avg_weight"),
            pl.col("weight").max().alias("max_weight"),
        )
        .sort(["time_held", "avg_weight"], descending=True)
        .head(15)
        .to_dicts()
    )
    return table_html(
        [
            {
                "symbol": row["symbol"],
                "held": format_pct(float(row["time_held"]) * 100, 1),
                "avg": format_pct(float(row["avg_weight"]) * 100, 1),
                "max": format_pct(float(row["max_weight"]) * 100, 1),
            }
            for row in rows
        ],
        [
            ("symbol", "Symbol"),
            ("held", "Time Held"),
            ("avg", "Avg Weight"),
            ("max", "Max Weight"),
        ],
    )


def _score_chart_symbols(
    composite: pl.DataFrame,
    buckets: pl.DataFrame,
    *,
    limit: int,
) -> list[str]:
    if (
        not buckets.is_empty()
        and {"symbol", "final_weight"}.issubset(buckets.columns)
    ):
        symbols = (
            buckets.group_by("symbol")
            .agg(pl.col("final_weight").abs().mean().alias("avg_abs_weight"))
            .sort("avg_abs_weight", descending=True)
            .head(limit)["symbol"]
            .to_list()
        )
        if symbols:
            return [str(symbol) for symbol in symbols]
    if "rank" in composite.columns:
        return [
            str(symbol)
            for symbol in (
                composite.group_by("symbol")
                .agg(pl.col("rank").mean().alias("avg_rank"))
                .sort("avg_rank")
                .head(limit)["symbol"]
                .to_list()
            )
        ]
    return [str(symbol) for symbol in composite["symbol"].unique().sort().head(limit).to_list()]


def _top_weighted_factors(factor_weights: pl.DataFrame, *, limit: int) -> list[str]:
    if factor_weights.is_empty() or not {"factor", "selected_weight"}.issubset(
        factor_weights.columns
    ):
        return []
    return [
        str(factor)
        for factor in (
            factor_weights.with_columns(pl.col("selected_weight").abs().alias("_abs_weight"))
            .sort("_abs_weight", descending=True)
            .head(limit)["factor"]
            .to_list()
        )
    ]


def _finite_plot_values(values: list[Any]) -> list[float | None]:
    return [_finite_or_none(value) for value in values]


def _finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        f_value = float(value)
    except (TypeError, ValueError):
        return None
    if f_value != f_value or f_value in {float("inf"), -float("inf")}:
        return None
    return f_value


def _format_report_value(value: object, *, pct: bool = False) -> str:
    finite = _finite_or_none(value)
    if finite is None:
        if isinstance(value, bool):
            return str(value)
        return "n/a" if value is None else str(value)
    if pct:
        return format_pct(finite * 100, 2)
    return format_num(finite, 4)


def _unavailable(message: str) -> str:
    return f"<p class='empty'>{message}</p>"


def _frame_table(frame: pl.DataFrame, columns: list[str]) -> str:
    if frame.is_empty():
        return table_html([], [(col, col) for col in columns], empty="No rows")
    selected = [col for col in columns if col in frame.columns]
    rows = []
    for row in frame.select(selected).head(50).to_dicts():
        rows.append(
            {
                key: (
                    format_pct(value * 100, 1)
                    if key.endswith("coverage") or key.endswith("overlap")
                    else format_num(value, 3)
                    if isinstance(value, float)
                    else value
                )
                for key, value in row.items()
            }
        )
    return table_html(rows, [(col, col.replace("_", " ").title()) for col in selected])
