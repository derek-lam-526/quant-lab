"""Static HTML report generation for portfolio backtests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from jinja2 import Template
from plotly.subplots import make_subplots

from quantlab.portfolio_lab.backtest import BacktestResult
from quantlab.portfolio_lab.metrics import drawdown_series
from quantlab.reports.html import (
    PLOTLY_CDN,
    format_num,
    format_pct,
    metric_class,
    style_figure,
    table_html,
    validate_report_inputs,
)

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ title }}</title>
<script src="{{ plotly_cdn }}"></script>
<style>
  :root {
    --bg: #f3f6f8; --surface: #ffffff; --ink: #17202a; --muted: #667085;
    --border: #d9e1e8; --accent: #155eef; --green: #067647; --red: #b42318;
    --amber: #b54708; --panel: #f8fafc;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink); font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  main { max-width: 1440px; margin: 0 auto; padding: 28px; }
  h1 { margin: 0; font-size: 28px; line-height: 1.2; letter-spacing: 0; }
  h2 { margin: 0 0 14px; font-size: 17px; letter-spacing: 0; }
  .subtitle { color: var(--muted); margin-top: 6px; font-size: 14px; }
  .grid { display: grid; gap: 16px; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin: 22px 0 18px; }
  .two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  section, .metric { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; }
  section { padding: 16px; margin-bottom: 16px; }
  .metric { padding: 14px; }
  .metric-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .metric-value { font-size: 22px; font-weight: 700; margin-top: 6px; }
  .positive { color: var(--green); } .negative { color: var(--red); } .neutral { color: var(--ink); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; table-layout: fixed; }
  th, td { padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: left; white-space: normal; overflow-wrap: anywhere; vertical-align: top; }
  th { color: var(--muted); background: var(--panel); font-weight: 650; position: sticky; top: 0; }
  .table-scroll { max-height: 420px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  .table-scroll.short { max-height: 260px; }
  .empty { color: var(--muted); margin: 0; }
  footer { color: var(--muted); text-align: center; font-size: 12px; margin: 28px 0 8px; }
  @media (max-width: 920px) { main { padding: 16px; } .two { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>{{ title }}</h1>
    <div class="subtitle">
      Model: {{ model_name }} | Period: {{ start }} to {{ end }} | Rebalance: {{ rebalance }} | Benchmark: {{ benchmark }}
    </div>
  </header>

  <div class="grid metrics">
    {% for card in metric_cards %}
    <div class="metric">
      <div class="metric-label">{{ card.label }}</div>
      <div class="metric-value {{ card.cls }}">{{ card.value }}</div>
    </div>
    {% endfor %}
  </div>

  <section>
    <h2>Executive Summary</h2>
    <div class="table-scroll short">{{ executive_summary_table }}</div>
  </section>

  <div class="grid two">
    <section>
      <h2>Benchmark Comparison</h2>
      <div class="table-scroll short">{{ benchmark_table }}</div>
    </section>
    <section>
      <h2>Drawdown and Tail Risk</h2>
      <div class="table-scroll short">{{ drawdown_table }}</div>
    </section>
  </div>

  <section>
    <h2>Performance Overview</h2>
    {{ performance_chart }}
  </section>

  <section>
    <h2>Allocation, Drift, and Turnover</h2>
    {{ allocation_chart }}
  </section>

  <section>
    <h2>Return and Risk Attribution</h2>
    <div class="table-scroll">{{ contribution_table }}</div>
  </section>

  <section>
    <h2>Allocation Drift</h2>
    <div class="table-scroll">{{ allocation_drift_table }}</div>
  </section>

  <div class="grid two">
    <section>
      <h2>Selection Rationale</h2>
      <div class="table-scroll">{{ selection_rationale_table }}</div>
    </section>
    <section>
      <h2>Frequently Selected</h2>
      <div class="table-scroll">{{ selection_persistence_table }}</div>
    </section>
  </div>

  <div class="grid two">
    <section>
      <h2>Diversification</h2>
      <div class="table-scroll short">{{ diversification_table }}</div>
    </section>
    <section>
      <h2>Rebalancing Analysis</h2>
      <div class="table-scroll short">{{ rebalance_analysis_table }}</div>
    </section>
  </div>

  <div class="grid two">
    <section>
      <h2>Regime Breakdown</h2>
      <div class="table-scroll">{{ regime_table }}</div>
    </section>
    <section>
      <h2>Scenario Performance</h2>
      <div class="table-scroll">{{ scenario_table }}</div>
    </section>
  </div>

  <section>
    <h2>Rebalance Trades</h2>
    <div class="table-scroll">{{ rebalance_table }}</div>
  </section>

  <section>
    <h2>Model Diagnostics</h2>
    <div class="table-scroll">{{ diagnostics_table }}</div>
  </section>

  <footer>Generated by QuantLab | {{ generated_at }}</footer>
</main>
</body>
</html>
"""


def _metric_cards(result: BacktestResult) -> list[dict[str, str]]:
    m = result.metrics
    return [
        {"label": "Total Return", "value": format_pct(m.get("total_return_pct"), 1, True), "cls": metric_class(m.get("total_return_pct"))},
        {"label": "CAGR", "value": format_pct(m.get("cagr_pct"), 2, True), "cls": metric_class(m.get("cagr_pct"))},
        {"label": "Excess CAGR", "value": format_pct(m.get("excess_cagr_pct"), 2, True), "cls": metric_class(m.get("excess_cagr_pct"))},
        {"label": "Benchmark CAGR", "value": format_pct(m.get("benchmark_cagr_pct"), 2, True), "cls": metric_class(m.get("benchmark_cagr_pct"))},
        {"label": "Sharpe", "value": format_num(m.get("sharpe"), 3), "cls": metric_class(m.get("sharpe"))},
        {"label": "Sortino", "value": format_num(m.get("sortino"), 3), "cls": metric_class(m.get("sortino"))},
        {"label": "Max Drawdown", "value": format_pct(m.get("max_drawdown_pct"), 1), "cls": metric_class(m.get("max_drawdown_pct"), False)},
        {"label": "DD Duration", "value": f"{int(m.get('max_drawdown_duration_days', 0)):,}d", "cls": "neutral"},
        {"label": "Ann. Vol", "value": format_pct(m.get("annualised_vol_pct"), 1), "cls": "neutral"},
        {"label": "Info Ratio", "value": format_num(m.get("information_ratio"), 3), "cls": metric_class(m.get("information_ratio"))},
        {"label": "Beta", "value": format_num(m.get("beta"), 2), "cls": "neutral"},
        {"label": "Alpha", "value": format_pct(m.get("alpha_pct"), 2, True), "cls": metric_class(m.get("alpha_pct"))},
        {"label": "Up Capture", "value": format_pct(m.get("up_capture_pct"), 1), "cls": metric_class(m.get("up_capture_pct"))},
        {"label": "Down Capture", "value": format_pct(m.get("down_capture_pct"), 1), "cls": metric_class(m.get("down_capture_pct"), False)},
    ]


def _executive_summary_table(result: BacktestResult) -> str:
    m = result.metrics
    excess = float(m.get("excess_return_pct", 0) or 0)
    outcome = "outperformed" if excess >= 0 else "underperformed"
    overall = (
        f"Portfolio {outcome} {result.config.benchmark} by "
        f"{format_pct(abs(excess), 2)} total return."
    )

    driver = "No asset contribution data available."
    risk = "No risk contribution data available."
    if not result.contribution.is_empty():
        contrib = result.contribution
        top_return = contrib.sort("return_contribution", descending=True).row(0, named=True)
        top_risk = contrib.sort("risk_contribution_proxy", descending=True).row(0, named=True)
        driver = (
            f"{top_return['symbol']} was the largest return contributor "
            f"({format_pct(top_return['return_contribution'] * 100, 2, True)})."
        )
        risk = (
            f"{top_risk['symbol']} carried the largest component risk share "
            f"({format_pct(top_risk['risk_contribution_proxy'] * 100, 1)})."
        )

    key_issue = "No single portfolio construction red flag stands out."
    action = "Keep monitoring benchmark capture, drift, and cost drag."
    effective = float(m.get("effective_holdings", 0) or 0)
    max_effective = max(1, len(result.config.symbols))
    turnover = float(m.get("total_turnover_pct", 0) or 0)
    cost_drag = float(m.get("rebalance_cost_pct", 0) or 0)
    down_capture = float(m.get("down_capture_pct", 0) or 0)
    if effective and effective < max_effective * 0.5:
        key_issue = f"Effective holdings are low at {format_num(effective, 2)}."
        action = "Reduce concentration or tighten max-weight constraints."
    elif down_capture > 100:
        key_issue = f"Down-capture is high at {format_pct(down_capture, 1)}."
        action = "Add defensive exposure or reduce equity beta in weak regimes."
    elif turnover > 300:
        key_issue = f"Turnover is elevated at {format_pct(turnover, 1)}."
        action = "Use a wider drift threshold or slower rebalance cadence."
    elif cost_drag > 0.5:
        key_issue = f"Rebalancing costs consumed {format_pct(cost_drag, 2)} of initial capital."
        action = "Check whether the rebalance rule justifies its friction."

    rows = [
        {"item": "Overall Result", "detail": overall},
        {"item": "Main Driver", "detail": driver},
        {"item": "Main Risk", "detail": risk},
        {"item": "Key Issue", "detail": key_issue},
        {"item": "Action Suggestion", "detail": action},
    ]
    return table_html(rows, [("item", "Item"), ("detail", "Interpretation")])


def _benchmark_table(result: BacktestResult) -> str:
    m = result.metrics
    bm = m.get("benchmark", {})
    rows = [
        ("Total Return", "total_return_pct", True, True),
        ("CAGR", "cagr_pct", True, True),
        ("Annualized Volatility", "annualised_vol_pct", False, False),
        ("Sharpe Ratio", "sharpe", True, True),
        ("Sortino Ratio", "sortino", True, True),
        ("Max Drawdown", "max_drawdown_pct", False, True),
        ("Calmar Ratio", "calmar", True, True),
        ("VaR 95%", "var_95_pct", False, True),
        ("CVaR 95%", "cvar_95_pct", False, True),
    ]
    out = []
    pct_keys = {
        "total_return_pct", "cagr_pct", "annualised_vol_pct", "max_drawdown_pct",
        "var_95_pct", "cvar_95_pct",
    }
    for label, key, positive_good, active_positive_good in rows:
        strat = m.get(key)
        bench = bm.get(key)
        active = None if strat is None or bench is None else float(strat) - float(bench)
        fmt = format_pct if key in pct_keys else format_num
        out.append({
            "metric": label,
            "strategy": (fmt(strat, 2), metric_class(strat, positive_good)),
            "benchmark": fmt(bench, 2),
            "active": (
                format_pct(active, 2, True) if key in pct_keys else format_num(active, 3),
                metric_class(active, active_positive_good),
            ),
        })

    out.extend([
        {"metric": "Alpha", "strategy": (format_pct(m.get("alpha_pct"), 2, True), metric_class(m.get("alpha_pct"))), "benchmark": "0.00%", "active": ""},
        {"metric": "Beta", "strategy": format_num(m.get("beta"), 3), "benchmark": "1.000", "active": ""},
        {"metric": "Tracking Error", "strategy": format_pct(m.get("tracking_error_pct"), 2), "benchmark": "0.00%", "active": ""},
        {"metric": "Information Ratio", "strategy": (format_num(m.get("information_ratio"), 3), metric_class(m.get("information_ratio"))), "benchmark": "n/a", "active": ""},
        {"metric": "Up Capture", "strategy": format_pct(m.get("up_capture_pct"), 1), "benchmark": "100.0%", "active": ""},
        {"metric": "Down Capture", "strategy": format_pct(m.get("down_capture_pct"), 1), "benchmark": "100.0%", "active": ""},
    ])
    return table_html(out, [
        ("metric", "Metric"),
        ("strategy", "Portfolio"),
        ("benchmark", result.config.benchmark),
        ("active", "Active"),
    ])


def _drawdown_table(result: BacktestResult) -> str:
    m = result.metrics
    rows = [
        {"metric": "Max Drawdown", "value": format_pct(m.get("max_drawdown_pct"), 2)},
        {"metric": "Average Drawdown", "value": format_pct(m.get("average_drawdown_pct"), 2)},
        {"metric": "Max Drawdown Duration", "value": f"{int(m.get('max_drawdown_duration_days', 0)):,} days"},
        {"metric": "Downside Volatility", "value": format_pct(m.get("downside_volatility_pct"), 2)},
        {"metric": "VaR 95%", "value": format_pct(m.get("var_95_pct"), 2)},
        {"metric": "CVaR 95%", "value": format_pct(m.get("cvar_95_pct"), 2)},
        {"metric": "Best Day", "value": format_pct(m.get("best_day_pct"), 2, True)},
        {"metric": "Worst Day", "value": format_pct(m.get("worst_day_pct"), 2, True)},
    ]
    return table_html(rows, [("metric", "Metric"), ("value", "Value")])


def _performance_chart(result: BacktestResult) -> str:
    eq = result.equity_curve
    ret = result.returns
    dd = drawdown_series(eq["portfolio_value"]) * 100
    dd_bench = drawdown_series(eq["benchmark_value"]) * 100

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.42, 0.22, 0.18, 0.18],
        vertical_spacing=0.035,
        subplot_titles=("Equity", "Drawdown", "Rolling Volatility", "Rolling Sharpe and Beta"),
    )
    x = eq["timestamp"].to_list()
    fig.add_trace(go.Scatter(x=x, y=eq["portfolio_value"].to_list(), name="Strategy", line=dict(color="#155eef", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=eq["benchmark_value"].to_list(), name=result.config.benchmark, line=dict(color="#667085", width=1.4, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=dd.to_list(), name="Strategy DD", line=dict(color="#b42318", width=1), fill="tozeroy", fillcolor="rgba(180,35,24,.16)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=dd_bench.to_list(), name="Benchmark DD", line=dict(color="#667085", width=1, dash="dash")), row=2, col=1)

    if not result.rolling_metrics.is_empty():
        rm = result.rolling_metrics
        rx = rm["timestamp"].to_list()
        fig.add_trace(go.Scatter(x=rx, y=(rm["rolling_vol"] * 100).to_list(), name="Rolling Vol", line=dict(color="#b54708")), row=3, col=1)
        fig.add_trace(go.Scatter(x=rx, y=rm["rolling_sharpe"].to_list(), name="Rolling Sharpe", line=dict(color="#067647")), row=4, col=1)
        fig.add_trace(go.Scatter(x=rx, y=rm["rolling_beta"].to_list(), name="Rolling Beta", line=dict(color="#7a5af8")), row=4, col=1)
    else:
        fig.add_trace(go.Histogram(x=ret["daily_return"].to_list(), name="Return Distribution", marker_color="#155eef"), row=3, col=1)

    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(ticksuffix="%", row=3, col=1)
    style_figure(fig, height=720)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="portfolio-performance")


def _allocation_chart(result: BacktestResult) -> str:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.56, 0.22, 0.22], vertical_spacing=0.04)
    wt = result.weight_history
    first_ts = result.equity_curve["timestamp"].min()
    if not wt.is_empty():
        symbols = sorted(wt["symbol"].unique().to_list())
        palette = ["#155eef", "#067647", "#b54708", "#7a5af8", "#b42318", "#0086c9", "#039855", "#dc6803", "#6941c6", "#475467"]
        for idx, sym in enumerate(symbols):
            sym_wt = wt.filter(pl.col("symbol") == sym).sort("timestamp")
            fig.add_trace(go.Scatter(
                x=sym_wt["timestamp"].to_list(),
                y=(sym_wt["weight"] * 100).to_list(),
                name=sym,
                stackgroup="one",
                line=dict(color=palette[idx % len(palette)], width=.5),
            ), row=1, col=1)
    if not result.turnover_history.is_empty():
        turnover_plot = result.turnover_history.filter(
            (pl.col("turnover") > 1e-12) & (pl.col("timestamp") != first_ts)
        )
        fig.add_trace(go.Bar(
            x=turnover_plot["timestamp"].to_list(),
            y=(turnover_plot["turnover"] * 100).to_list(),
            name="Rebalance Turnover",
            marker_color="#b54708",
            hovertemplate="%{x|%Y-%m-%d}<br>Turnover: %{y:.2f}%<extra></extra>",
        ), row=2, col=1)
    if not result.cost_history.is_empty():
        cost_plot = result.cost_history.filter(
            (pl.col("cost") > 1e-12) & (pl.col("timestamp") != first_ts)
        )
        fig.add_trace(go.Bar(
            x=cost_plot["timestamp"].to_list(),
            y=cost_plot["cost"].to_list(),
            name="Rebalance Cost",
            marker_color="#b42318",
            hovertemplate="%{x|%Y-%m-%d}<br>Cost: $%{y:,.2f}<extra></extra>",
        ), row=3, col=1)
    fig.update_yaxes(ticksuffix="%", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    fig.update_yaxes(tickprefix="$", row=3, col=1)
    style_figure(fig, height=620)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="portfolio-allocation")


def _contribution_table(result: BacktestResult) -> str:
    rows = []
    if not result.contribution.is_empty():
        for row in result.contribution.sort("return_contribution", descending=True).to_dicts():
            ret = row["return_contribution"] * 100
            rows.append({
                "symbol": row["symbol"],
                "avg_weight": format_pct(row.get("average_weight", 0) * 100, 1),
                "asset_return": (format_pct(row.get("asset_return", 0) * 100, 2, True), metric_class(row.get("asset_return", 0))),
                "return": (format_pct(ret, 2, True), metric_class(ret)),
                "risk": format_pct(row["risk_contribution_proxy"] * 100, 1),
                "time_held": format_pct(row.get("time_held_pct", 0) * 100, 0),
                "turnover": f"${row['turnover']:,.0f}",
                "cost": f"${row['cost']:,.2f}",
            })
    return table_html(rows, [
        ("symbol", "Symbol"),
        ("avg_weight", "Avg Weight"),
        ("asset_return", "Asset Return"),
        ("return", "Return Contribution"),
        ("risk", "Risk Contribution"),
        ("time_held", "Time Held"),
        ("turnover", "Turnover"),
        ("cost", "Cost"),
    ], empty="No contribution data")


def _allocation_drift_table(result: BacktestResult) -> str:
    wt = result.weight_history
    if wt.is_empty():
        return table_html([], [("symbol", "Symbol")], empty="No allocation data")

    rebalance_dates = set(result.rebalance_dates)
    records = wt.sort(["timestamp", "symbol"]).to_dicts()
    target: dict[str, float] = {}
    drift_values: dict[str, list[float]] = {s: [] for s in result.config.symbols}
    latest_target: dict[str, float] = {}
    latest_weight: dict[str, float] = {}

    for row in records:
        ts = row["timestamp"]
        day = ts.date() if hasattr(ts, "date") else ts
        symbol = row["symbol"]
        weight = float(row["weight"])
        latest_weight[symbol] = weight
        if day in rebalance_dates:
            target[symbol] = weight
            latest_target[symbol] = weight
        drift_values.setdefault(symbol, []).append(abs(weight - target.get(symbol, weight)))

    rows = []
    grouped = (
        wt.group_by("symbol")
        .agg([
            pl.col("weight").mean().alias("avg_weight"),
            pl.col("weight").max().alias("max_weight"),
            pl.col("weight").min().alias("min_weight"),
            (pl.col("weight") > 0.0001).mean().alias("time_held"),
        ])
        .sort("symbol")
    )
    for row in grouped.to_dicts():
        symbol = row["symbol"]
        drifts = drift_values.get(symbol, [])
        rows.append({
            "symbol": symbol,
            "target": format_pct(latest_target.get(symbol, 0) * 100, 1),
            "actual": format_pct(latest_weight.get(symbol, 0) * 100, 1),
            "avg": format_pct(row["avg_weight"] * 100, 1),
            "max": format_pct(row["max_weight"] * 100, 1),
            "min": format_pct(row["min_weight"] * 100, 1),
            "avg_drift": format_pct((float(np.mean(drifts)) if drifts else 0.0) * 100, 2),
            "max_drift": format_pct((float(np.max(drifts)) if drifts else 0.0) * 100, 2),
            "time_held": format_pct(row["time_held"] * 100, 0),
        })
    return table_html(rows, [
        ("symbol", "Symbol"),
        ("target", "Last Target"),
        ("actual", "Current"),
        ("avg", "Avg"),
        ("max", "Max"),
        ("min", "Min"),
        ("avg_drift", "Avg Drift"),
        ("max_drift", "Max Drift"),
        ("time_held", "Time Held"),
    ])


def _selection_tables(result: BacktestResult) -> tuple[str, str]:
    selection = result.selection_history
    latest_columns = [
        ("symbol", "Symbol"),
        ("rank", "Rank"),
        ("selected", "Selected"),
        ("composite", "Composite"),
        ("factor_scores", "Factor Scores"),
        ("pre_policy", "Pre Policy"),
        ("final", "Final"),
        ("trade", "Trade"),
        ("policy", "Policy"),
    ]
    if selection.is_empty():
        empty = table_html([], latest_columns, empty="No constituent diagnostics saved")
        return empty, empty

    latest_ts = selection["timestamp"].max()
    latest = selection.filter(pl.col("timestamp") == latest_ts).sort(
        ["selected", "rank", "symbol"],
        descending=[True, False, False],
    )
    score_cols = [
        col
        for col in latest.columns
        if col.endswith("_score") and col != "composite_score"
    ]
    rows = []
    for row in latest.head(40).to_dicts():
        factor_scores = ", ".join(
            f"{col.replace('_score', '')}:{format_num(row.get(col), 2)}"
            for col in score_cols
            if row.get(col) is not None
        )
        rows.append({
            "symbol": row["symbol"],
            "rank": "n/a" if row.get("rank") is None else int(row["rank"]),
            "selected": "yes" if row.get("selected") else "no",
            "composite": format_num(row.get("composite_score"), 3),
            "factor_scores": factor_scores or "n/a",
            "pre_policy": format_pct(float(row.get("pre_policy_weight", 0)) * 100, 1),
            "final": format_pct(float(row.get("final_weight", 0)) * 100, 1),
            "trade": (
                f"{row.get('trade_direction', 'hold')} "
                f"${float(row.get('trade_value', 0) or 0):,.0f}"
            ),
            "policy": row.get("policy_notes") or "",
        })

    persistent = (
        selection
        .group_by("symbol")
        .agg([
            pl.col("selected").mean().alias("selection_rate"),
            pl.col("selected").sum().alias("selected_count"),
            pl.col("final_weight").mean().alias("avg_final_weight"),
            pl.col("composite_score").mean().alias("avg_composite_score"),
            pl.col("rank").mean().alias("avg_rank"),
        ])
        .sort(["selected_count", "avg_final_weight"], descending=True)
    )
    persistent_rows = []
    for row in persistent.head(40).to_dicts():
        persistent_rows.append({
            "symbol": row["symbol"],
            "selected": f"{int(row['selected_count']):,}",
            "rate": format_pct(float(row["selection_rate"]) * 100, 1),
            "avg_weight": format_pct(float(row["avg_final_weight"]) * 100, 1),
            "avg_rank": format_num(row.get("avg_rank"), 2),
            "avg_score": format_num(row.get("avg_composite_score"), 3),
        })

    return (
        table_html(rows, latest_columns, empty="No latest selection diagnostics"),
        table_html(persistent_rows, [
            ("symbol", "Symbol"),
            ("selected", "Selected"),
            ("rate", "Selection Rate"),
            ("avg_weight", "Avg Final Weight"),
            ("avg_rank", "Avg Rank"),
            ("avg_score", "Avg Score"),
        ], empty="No selection persistence diagnostics"),
    )


def _diversification_table(result: BacktestResult) -> str:
    m = result.metrics
    rows = [
        {"metric": "Effective Number of Holdings", "value": format_num(m.get("effective_holdings"), 2)},
        {"metric": "Diversification Ratio", "value": format_num(m.get("diversification_ratio"), 3)},
        {"metric": "HHI Concentration", "value": format_num(m.get("hhi"), 4)},
        {"metric": "Top Holding Concentration", "value": format_pct(m.get("top_1_concentration_pct"), 1)},
        {"metric": "Top 3 Concentration", "value": format_pct(m.get("top_3_concentration_pct"), 1)},
    ]
    return table_html(rows, [("metric", "Metric"), ("value", "Value")])


def _rebalance_analysis_table(result: BacktestResult) -> str:
    m = result.metrics
    rows = [
        {"metric": "Rebalance Frequency", "value": result.config.rebalance_frequency},
        {"metric": "Rebalance Day", "value": result.config.rebalance_day},
        {"metric": "Execution Lag", "value": f"{result.config.execution_lag_bars} bars"},
        {"metric": "Scheduled Rebalance Count", "value": f"{len(result.rebalance_dates):,}"},
        {"metric": "Executed Rebalance Count", "value": f"{int(m.get('executed_rebalance_count', 0)):,}"},
        {"metric": "Average Rebalance Size", "value": format_pct(m.get("average_rebalance_size_pct"), 2)},
        {"metric": "Total Turnover", "value": format_pct(m.get("total_turnover_pct"), 2)},
        {"metric": "Rebalance Cost", "value": f"${float(m.get('total_rebalance_cost', 0) or 0):,.2f}"},
        {"metric": "Cost Drag", "value": format_pct(m.get("rebalance_cost_pct"), 3)},
        {"metric": "Uninvested Cash Drag", "value": format_pct(m.get("cash_drag_pct"), 2)},
    ]
    return table_html(rows, [("metric", "Metric"), ("value", "Value")])


def _scenario_table(result: BacktestResult) -> str:
    ret = result.returns
    if ret.is_empty():
        return table_html([], [("scenario", "Scenario")], empty="No return history")

    r = ret["daily_return"].to_numpy()
    b = ret["benchmark_return"].to_numpy()
    scenarios = [
        ("Benchmark Up Days", b > 0),
        ("Benchmark Down Days", b < 0),
        ("Benchmark Worst 5% Days", b <= np.percentile(b, 5)),
        ("Portfolio Worst 5% Days", r <= np.percentile(r, 5)),
    ]
    rows = []
    for label, mask in scenarios:
        if not np.any(mask):
            continue
        port_mean = float(np.mean(r[mask]) * 100)
        bench_mean = float(np.mean(b[mask]) * 100)
        rows.append({
            "scenario": label,
            "portfolio": (format_pct(port_mean, 2, True), metric_class(port_mean)),
            "benchmark": (format_pct(bench_mean, 2, True), metric_class(bench_mean)),
            "difference": (format_pct(port_mean - bench_mean, 2, True), metric_class(port_mean - bench_mean)),
            "observations": f"{int(np.sum(mask)):,}",
        })
    return table_html(rows, [
        ("scenario", "Scenario"),
        ("portfolio", "Avg Portfolio Day"),
        ("benchmark", "Avg Benchmark Day"),
        ("difference", "Difference"),
        ("observations", "Observations"),
    ])


def _rebalance_table(result: BacktestResult) -> str:
    rows = []
    trades = result.trades.sort("timestamp", descending=True).head(160) if not result.trades.is_empty() else result.trades
    for row in trades.to_dicts():
        rows.append({
            "timestamp": str(row["timestamp"])[:19],
            "symbol": row["symbol"],
            "direction": row["direction"],
            "shares": format_num(row["delta_shares"], 3),
            "value": f"${row['trade_value']:,.0f}",
            "cost": f"${row['cost']:,.2f}",
        })
    return table_html(rows, [
        ("timestamp", "Timestamp"),
        ("symbol", "Symbol"),
        ("direction", "Direction"),
        ("shares", "Delta Shares"),
        ("value", "Trade Value"),
        ("cost", "Cost"),
    ], empty="No rebalance trades")


def _regime_table(result: BacktestResult) -> str:
    if result.regime_history.is_empty():
        return table_html([], [("regime", "Regime")], empty="No regime history for this model")

    regimes = result.regime_history.sort("timestamp")
    returns = result.returns.sort("timestamp")
    try:
        labelled = returns.join_asof(regimes, on="timestamp", strategy="backward").drop_nulls("regime")
    except Exception:
        labelled = pl.DataFrame()

    rows = []
    if not labelled.is_empty():
        summary = (
            labelled.group_by("regime")
            .agg([
                pl.len().alias("bars"),
                (pl.col("daily_return").mean() * 252 * 100).alias("ann_return"),
                (pl.col("daily_return").std() * np.sqrt(252) * 100).alias("ann_vol"),
                (pl.col("daily_return") > 0).mean().mul(100).alias("win_rate"),
            ])
            .sort("regime")
        )
        for row in summary.to_dicts():
            rows.append({
                "regime": row["regime"],
                "bars": row["bars"],
                "return": format_pct(row["ann_return"], 2, True),
                "vol": format_pct(row["ann_vol"], 2),
                "win": format_pct(row["win_rate"], 1),
            })
    else:
        for row in regimes.to_dicts():
            rows.append({
                "regime": row["regime"],
                "bars": "n/a",
                "return": "n/a",
                "vol": "n/a",
                "win": "n/a",
            })
    return table_html(rows, [
        ("regime", "Regime"),
        ("bars", "Bars"),
        ("return", "Ann. Return"),
        ("vol", "Ann. Vol"),
        ("win", "Win Rate"),
    ])


def _diagnostics_table(result: BacktestResult) -> str:
    m = result.metrics
    rows = [
        {"field": "Model", "value": result.model_name},
        {"field": "Symbols", "value": ", ".join(result.config.symbols)},
        {"field": "Rebalance Frequency", "value": result.config.rebalance_frequency},
        {"field": "Rebalance Day", "value": result.config.rebalance_day},
        {"field": "Execution Lag", "value": f"{result.config.execution_lag_bars} bars"},
        {"field": "Allocation Lookback", "value": result.config.allocation_lookback},
        {"field": "Slippage", "value": f"{result.config.slippage_bps:.2f} bps"},
        {"field": "Commission", "value": f"{result.config.commission_pct:.4%}"},
        {"field": "Min Rebalance Drift", "value": f"{result.config.min_rebalance_drift:.2%}"},
        {"field": "Cash Return Mode", "value": result.config.cash_return_mode},
        {"field": "Allow Leverage", "value": str(result.config.allow_leverage)},
        {"field": "Max Gross Exposure", "value": f"{result.config.max_gross_exposure:.2f}x"},
        {"field": "Max Turnover", "value": "n/a" if result.config.max_turnover is None else f"{result.config.max_turnover:.2%}"},
        {"field": "Scheduled Rebalance Count", "value": f"{len(result.rebalance_dates):,}"},
        {"field": "Executed Rebalance Count", "value": f"{int(m.get('executed_rebalance_count', 0)):,}"},
        {"field": "Benchmark", "value": result.config.benchmark},
        {"field": "Income/Yield Data", "value": "Not available from adjusted-price inputs"},
    ]
    return table_html(rows, [("field", "Field"), ("value", "Value")])


def generate_portfolio_report(result: BacktestResult, output_path: Path) -> Path:
    """Render an HTML portfolio report from a BacktestResult."""
    validate_report_inputs({
        "equity_curve": result.equity_curve,
        "returns": result.returns,
        "weight_history": result.weight_history,
    })
    selection_rationale_table, selection_persistence_table = _selection_tables(result)
    html = Template(_TEMPLATE).render(
        plotly_cdn=PLOTLY_CDN,
        title=result.config.name,
        model_name=result.model_name,
        start=str(result.equity_curve["timestamp"].min())[:10],
        end=str(result.equity_curve["timestamp"].max())[:10],
        rebalance=result.config.rebalance_frequency,
        benchmark=result.config.benchmark,
        metric_cards=_metric_cards(result),
        executive_summary_table=_executive_summary_table(result),
        benchmark_table=_benchmark_table(result),
        drawdown_table=_drawdown_table(result),
        performance_chart=_performance_chart(result),
        allocation_chart=_allocation_chart(result),
        contribution_table=_contribution_table(result),
        allocation_drift_table=_allocation_drift_table(result),
        selection_rationale_table=selection_rationale_table,
        selection_persistence_table=selection_persistence_table,
        diversification_table=_diversification_table(result),
        rebalance_analysis_table=_rebalance_analysis_table(result),
        rebalance_table=_rebalance_table(result),
        regime_table=_regime_table(result),
        scenario_table=_scenario_table(result),
        diagnostics_table=_diagnostics_table(result),
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
