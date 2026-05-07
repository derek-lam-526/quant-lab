"""Static HTML tear sheets for factor research runs."""

from __future__ import annotations

import json
from pathlib import Path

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
  </header>
  <div class="grid metrics">{{ metric_cards }}</div>
  <section><h2>Factor Scorecard</h2><div class="table-scroll">{{ scorecard }}</div></section>
  <div class="grid two">
    <section><h2>IC History</h2>{{ ic_chart }}</section>
    <section><h2>Quantile Spread</h2>{{ spread_chart }}</section>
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


def generate_factor_report(run_path: Path, output_path: Path | None = None) -> Path:
    """Generate a static factor tear sheet from saved artifacts."""

    run_path = Path(run_path)
    output_path = output_path or run_path / "report.html"
    metadata = _load_metadata(run_path)
    summary = _load_summary(run_path)

    rows = []
    if not summary.is_empty():
        for row in summary.sort(["factor", "horizon"]).iter_rows(named=True):
            rows.append({
                "factor": row["factor"],
                "horizon": f"{int(row['horizon'])}d",
                "rank_ic": format_num(row.get("mean_rank_ic"), 4),
                "icir": format_num(row.get("icir"), 3),
                "spread": format_pct(float(row.get("quantile_spread_return", 0)) * 100, 3, True),
                "spread_sharpe": format_num(row.get("spread_sharpe"), 3),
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
        ("spread_sharpe", "Spread Sharpe"),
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
        "metric_cards": metric_cards or _card("Status", "No metrics"),
        "scorecard": scorecard,
        "ic_chart": pio.to_html(style_figure(ic_fig, 360), include_plotlyjs=False, full_html=False),
        "spread_chart": pio.to_html(style_figure(spread_fig, 360), include_plotlyjs=False, full_html=False),
        "correlation_chart": corr_chart,
        "weights_table": weights_table,
    }.items():
        html = html.replace("{{ " + key + " }}", str(value))
    output_path.write_text(html, encoding="utf-8")
    return output_path
