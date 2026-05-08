"""Static HTML tear sheets for factor research runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl

from quantlab.reports.html import PLOTLY_CDN, format_num, format_pct, style_figure, table_html

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ title }}</title>
<script src="{{ plotly_cdn }}"></script>
<style>
  :root { --bg:#f3f6f8; --surface:#fff; --ink:#17202a; --muted:#667085; --border:#d9e1e8; --panel:#f8fafc; --green:#067647; --red:#b42318; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
  main { max-width:1440px; margin:0 auto; padding:28px; }
  h1 { margin:0; font-size:28px; line-height:1.2; letter-spacing:0; }
  h2 { margin:0 0 14px; font-size:17px; letter-spacing:0; }
  .subtitle { color:var(--muted); margin-top:6px; font-size:14px; }
  .grid { display:grid; gap:16px; }
  .two { grid-template-columns:repeat(2,minmax(0,1fr)); }
  section, .metric { background:var(--surface); border:1px solid var(--border); border-radius:8px; }
  section { padding:16px; margin-bottom:16px; }
  .metrics { grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); margin:22px 0 18px; }
  .metric { padding:14px; }
  .metric-label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
  .metric-value { font-size:22px; font-weight:700; margin-top:6px; }
  table { width:100%; border-collapse:collapse; font-size:12px; table-layout:fixed; }
  th,td { padding:8px 9px; border-bottom:1px solid var(--border); text-align:left; overflow-wrap:anywhere; vertical-align:top; }
  th { color:var(--muted); background:var(--panel); font-weight:650; position:sticky; top:0; }
  .table-scroll { max-height:420px; overflow:auto; border:1px solid var(--border); border-radius:8px; }
  .positive { color:var(--green); } .negative { color:var(--red); } .neutral { color:var(--ink); }
  .empty { color:var(--muted); }
  @media (max-width:920px) { main { padding:16px; } .two { grid-template-columns:1fr; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>{{ title }}</h1>
    <div class="subtitle">Universe: {{ universe }} | Run: {{ run_id }}</div>
    <div class="subtitle">Notebook: <a href="{{ notebook_href }}">{{ notebook_name }}</a></div>
  </header>
  <div class="grid metrics">{{ metric_cards }}</div>
  <section><h2>Factor Scorecard</h2><div class="table-scroll">{{ scorecard }}</div></section>
  <div class="grid two">
    <section><h2>Latest Top Constituents</h2><div class="table-scroll">{{ latest_top_constituents }}</div></section>
    <section><h2>Persistent Top Constituents</h2><div class="table-scroll">{{ persistent_constituents }}</div></section>
  </div>
  <div class="grid two">
    <section><h2>IC History</h2>{{ ic_chart }}</section>
    <section><h2>Quantile Spread</h2>{{ spread_chart }}</section>
  </div>
  <div class="grid two">
    <section><h2>Quantile Cumulative Returns</h2>{{ quantile_chart }}</section>
    <section><h2>Transition Matrix</h2>{{ transition_chart }}</section>
  </div>
  <div class="grid two">
    <section><h2>Factor Correlation</h2>{{ correlation_chart }}</section>
    <section><h2>Optimized Factor Weights</h2><div class="table-scroll">{{ weights_table }}</div></section>
  </div>
</main>
</body>
</html>
"""


def _card(label: str, value: str, cls: str = "neutral") -> str:
    return f"<div class='metric'><div class='metric-label'>{label}</div><div class='metric-value {cls}'>{value}</div></div>"


def _load_summary(run_path: Path) -> pl.DataFrame:
    path = run_path / "evaluation_summary.parquet"
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


def _load_metadata(run_path: Path) -> dict:
    path = run_path / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def generate_factor_notebook(run_path: Path, output_path: Path | None = None) -> Path:
    """Generate a small interactive notebook preloaded with saved factor artifacts."""

    run_path = Path(run_path)
    output_path = output_path or run_path / "factor_research.ipynb"
    run_literal = json.dumps(str(run_path.resolve()))
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Factor Research Drilldown\n",
                    "\n",
                    "This notebook loads the saved QuantLab factor artifacts for interactive analysis.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    "import polars as pl\n",
                    "import plotly.express as px\n",
                    "\n",
                    f"run_path = Path({run_literal})\n",
                    "summary = pl.read_parquet(run_path / 'evaluation_summary.parquet')\n",
                    "summary.sort('icir', descending=True)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "eval_dir = run_path / 'evaluations'\n",
                    "quantile_files = sorted(eval_dir.glob('*_quantiles.parquet'))\n",
                    "df = pl.read_parquet(quantile_files[0])\n",
                    "q_cols = [c for c in df.columns if c.startswith('q') and c.endswith('_return')]\n",
                    "long = df.select(['timestamp'] + q_cols).unpivot(index='timestamp', variable_name='quantile', value_name='return')\n",
                    "long = long.with_columns(((1 + pl.col('return')).cum_prod().over('quantile') - 1).alias('cumulative_return'))\n",
                    "px.line(long.to_pandas(), x='timestamp', y='cumulative_return', color='quantile')\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "alphalens_dir = run_path / 'alphalens'\n",
                    "factor_data_files = sorted(alphalens_dir.glob('*_factor_data.parquet'))\n",
                    "factor_data = pl.read_parquet(factor_data_files[0]) if factor_data_files else pl.DataFrame()\n",
                    "factor_data.head()\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return output_path


def _load_constituents(run_path: Path) -> pl.DataFrame:
    const_dir = run_path / "constituents"
    if not const_dir.exists():
        return pl.DataFrame()
    frames = [pl.read_parquet(path) for path in sorted(const_dir.glob("*_constituents.parquet"))]
    frames = [frame for frame in frames if not frame.is_empty()]
    return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()


def _constituent_tables(run_path: Path) -> tuple[str, str]:
    constituents = _load_constituents(run_path)
    columns = [
        ("timestamp", "Date"),
        ("factor", "Factor"),
        ("asset", "Asset"),
        ("rank", "Rank"),
        ("score", "Score"),
        ("quantile", "Q"),
    ]
    if constituents.is_empty():
        empty = table_html([], columns, empty="No constituent diagnostics saved")
        return empty, empty

    max_quantile = int(constituents["quantile"].max())
    latest_ts = constituents["timestamp"].max()
    latest = (
        constituents
        .filter((pl.col("timestamp") == latest_ts) & (pl.col("quantile") == max_quantile))
        .sort(["factor", "rank"])
        .head(40)
    )
    latest_rows = []
    for row in latest.to_dicts():
        latest_rows.append({
            "timestamp": str(row["timestamp"])[:10],
            "factor": row["factor"],
            "asset": row["asset"],
            "rank": row["rank"],
            "score": format_num(row["score"], 3),
            "quantile": f"Q{row['quantile']}",
        })

    persistent = (
        constituents
        .filter(pl.col("quantile") == max_quantile)
        .group_by(["factor", "asset"])
        .agg([
            pl.len().alias("top_days"),
            pl.col("score").mean().alias("avg_score"),
            pl.col("rank").mean().alias("avg_rank"),
        ])
        .sort(["factor", "top_days", "avg_score"], descending=[False, True, True])
        .head(40)
    )
    persistent_rows = []
    total_dates = max(1, constituents["timestamp"].n_unique())
    for row in persistent.to_dicts():
        persistent_rows.append({
            "factor": row["factor"],
            "asset": row["asset"],
            "top_days": f"{int(row['top_days']):,}",
            "top_rate": format_pct(float(row["top_days"]) / total_dates * 100, 1),
            "avg_rank": format_num(row["avg_rank"], 2),
            "avg_score": format_num(row["avg_score"], 3),
        })

    return (
        table_html(latest_rows, columns, empty="No latest top-quantile constituents"),
        table_html(persistent_rows, [
            ("factor", "Factor"),
            ("asset", "Asset"),
            ("top_days", "Top Days"),
            ("top_rate", "Top Rate"),
            ("avg_rank", "Avg Rank"),
            ("avg_score", "Avg Score"),
        ], empty="No persistent top-quantile constituents"),
    )


def generate_factor_report(run_path: Path, output_path: Path | None = None) -> Path:
    """Generate a static factor tear sheet from saved artifacts."""

    run_path = Path(run_path)
    output_path = output_path or run_path / "report.html"
    metadata = _load_metadata(run_path)
    summary = _load_summary(run_path)
    notebook_path = generate_factor_notebook(run_path)
    latest_top_constituents, persistent_constituents = _constituent_tables(run_path)

    rows = []
    if not summary.is_empty():
        for row in summary.sort(["factor", "horizon"]).iter_rows(named=True):
            rows.append({
                "factor": row["factor"],
                "horizon": f"{int(row['horizon'])}d",
                "rank_ic": format_num(row.get("mean_rank_ic"), 4),
                "icir": format_num(row.get("icir"), 3),
                "spread": format_pct(float(row.get("quantile_spread_return", 0)) * 100, 3, True),
                "net_spread": format_pct(float(row.get("cost_adjusted_spread_return", 0)) * 100, 3, True),
                "spread_sharpe": format_num(row.get("spread_sharpe"), 3),
                "net_sharpe": format_num(row.get("cost_adjusted_spread_sharpe"), 3),
                "hit_rate": format_pct(float(row.get("hit_rate", 0)) * 100, 1),
                "turnover": format_pct(float(row.get("turnover", 0)) * 100, 1),
                "coverage": format_pct(float(row.get("coverage", 0)) * 100, 1),
            })
    scorecard = table_html(rows, [
        ("factor", "Factor"),
        ("horizon", "Horizon"),
        ("rank_ic", "Rank IC"),
        ("icir", "ICIR"),
        ("spread", "Spread"),
        ("net_spread", "Net Spread"),
        ("spread_sharpe", "Spread Sharpe"),
        ("net_sharpe", "Net Sharpe"),
        ("hit_rate", "Hit Rate"),
        ("turnover", "Turnover"),
        ("coverage", "Coverage"),
    ])

    metric_cards = ""
    if rows:
        best = summary.sort("icir", descending=True).row(0, named=True)
        metric_cards += _card("Best ICIR", f"{best['factor']} {format_num(best['icir'], 2)}", "positive")
        metric_cards += _card("Factors", str(len(set(summary["factor"].to_list()))))
        metric_cards += _card("Horizons", ", ".join(str(h) for h in sorted(set(summary["horizon"].to_list()))))
        metric_cards += _card("Mean Coverage", format_pct(float(summary["coverage"].mean()) * 100, 1))

    eval_dir = run_path / "evaluations"
    ic_fig = go.Figure()
    spread_fig = go.Figure()
    quantile_fig = go.Figure()
    for ic_path in sorted(eval_dir.glob("*_ic.parquet"))[:12] if eval_dir.exists() else []:
        label = ic_path.name.replace("_ic.parquet", "")
        df = pl.read_parquet(ic_path)
        if not df.is_empty():
            ic_fig.add_trace(go.Scatter(x=df["timestamp"].to_list(), y=df["rank_ic"].to_list(), mode="lines", name=label))
    for q_path in sorted(eval_dir.glob("*_quantiles.parquet"))[:12] if eval_dir.exists() else []:
        label = q_path.name.replace("_quantiles.parquet", "")
        df = pl.read_parquet(q_path)
        if not df.is_empty():
            spread_fig.add_trace(go.Scatter(x=df["timestamp"].to_list(), y=(df["spread_return"] * 100).to_list(), mode="lines", name=label))
            if "cost_adjusted_spread_return" in df.columns:
                spread_fig.add_trace(go.Scatter(
                    x=df["timestamp"].to_list(),
                    y=(df["cost_adjusted_spread_return"] * 100).to_list(),
                    mode="lines",
                    name=f"{label} net",
                    line={"dash": "dot"},
                ))
    for q_path in sorted(eval_dir.glob("*_quantiles.parquet"))[:4] if eval_dir.exists() else []:
        label = q_path.name.replace("_quantiles.parquet", "")
        df = pl.read_parquet(q_path)
        q_cols = [c for c in df.columns if c.startswith("q") and c.endswith("_return")]
        for q_col in q_cols:
            returns = np.nan_to_num(df[q_col].to_numpy(), nan=0.0)
            cumulative = np.cumprod(returns + 1) - 1
            quantile_fig.add_trace(go.Scatter(
                x=df["timestamp"].to_list(),
                y=(cumulative * 100).tolist(),
                mode="lines",
                name=f"{label} {q_col.replace('_return', '').upper()}",
            ))

    transition_chart = "<p class='empty'>No transition matrix artifact.</p>"
    transition_paths = sorted(eval_dir.glob("*_transition.parquet")) if eval_dir.exists() else []
    if transition_paths:
        transition = pl.read_parquet(transition_paths[0])
        if not transition.is_empty():
            q_values = sorted(set(transition["from_quantile"].to_list()))
            z = []
            for from_q in q_values:
                row = transition.filter(pl.col("from_quantile") == from_q).sort("to_quantile")
                z.append((row["probability"] * 100).to_list())
            fig = go.Figure(data=go.Heatmap(
                z=z,
                x=[f"Q{q}" for q in q_values],
                y=[f"Q{q}" for q in q_values],
                colorscale="Blues",
                zmin=0,
                zmax=100,
            ))
            transition_chart = pio.to_html(style_figure(fig, 360), include_plotlyjs=False, full_html=False)

    corr_chart = "<p class='empty'>No factor correlation artifact.</p>"
    corr_path = run_path / "factor_correlation.parquet"
    if corr_path.exists():
        corr = pl.read_parquet(corr_path)
        factors = [c for c in corr.columns if c != "factor"]
        matrix = corr.select(factors).to_numpy()
        fig = go.Figure(data=go.Heatmap(z=matrix, x=factors, y=corr["factor"].to_list(), colorscale="RdBu", zmin=-1, zmax=1))
        corr_chart = pio.to_html(style_figure(fig, 360), include_plotlyjs=False, full_html=False)

    weights_rows = []
    weights_path = run_path / "factor_weights.json"
    if weights_path.exists():
        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        for factor, weight in payload.get("weights", {}).items():
            weights_rows.append({"factor": factor, "weight": format_pct(float(weight) * 100, 2)})
    weights_table = table_html(weights_rows, [("factor", "Factor"), ("weight", "Weight")], empty="No optimized weights saved")

    html = _TEMPLATE
    for key, value in {
        "title": "Factor Research Tear Sheet",
        "plotly_cdn": PLOTLY_CDN,
        "universe": metadata.get("universe", "unknown"),
        "run_id": metadata.get("run_id", run_path.name),
        "notebook_href": notebook_path.name,
        "notebook_name": notebook_path.name,
        "metric_cards": metric_cards or _card("Status", "No metrics"),
        "scorecard": scorecard,
        "latest_top_constituents": latest_top_constituents,
        "persistent_constituents": persistent_constituents,
        "ic_chart": pio.to_html(style_figure(ic_fig, 360), include_plotlyjs=False, full_html=False),
        "spread_chart": pio.to_html(style_figure(spread_fig, 360), include_plotlyjs=False, full_html=False),
        "quantile_chart": pio.to_html(style_figure(quantile_fig, 360), include_plotlyjs=False, full_html=False),
        "transition_chart": transition_chart,
        "correlation_chart": corr_chart,
        "weights_table": weights_table,
    }.items():
        html = html.replace("{{ " + key + " }}", str(value))
    output_path.write_text(html, encoding="utf-8")
    return output_path
