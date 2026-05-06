"""Static HTML report generation for active trading backtests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import plotly.graph_objects as go
import plotly.io as pio
from jinja2 import Template
from plotly.subplots import make_subplots

from quantlab.reports.html import (
    PLOTLY_CDN,
    format_num,
    format_pct,
    metric_class,
    plot_values,
    rolling_sharpe,
    style_figure,
    table_html,
    validate_report_inputs,
)
from quantlab.trading_lab.backtest import TradingBacktestResult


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
  header { margin-bottom: 22px; }
  h1 { margin: 0; font-size: 28px; line-height: 1.2; letter-spacing: 0; }
  h2 { margin: 0 0 14px; font-size: 17px; letter-spacing: 0; }
  .subtitle { color: var(--muted); margin-top: 6px; font-size: 14px; }
  .grid { display: grid; gap: 16px; }
  .metrics { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); margin-bottom: 18px; }
  .two { grid-template-columns: minmax(0, 1.4fr) minmax(360px, 0.8fr); }
  .metric-note { color: var(--muted); font-size: 12px; margin: -6px 0 12px; }
  .strategy-spec { display: grid; grid-template-columns: minmax(0, 1.2fr) minmax(280px, .8fr); gap: 16px; }
  .strategy-spec p { margin: 0; line-height: 1.5; color: var(--ink); }
  .rules { margin: 0; padding-left: 20px; line-height: 1.45; }
  .rules li { margin-bottom: 6px; }
  section, .metric { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; }
  section { padding: 16px; margin-bottom: 16px; }
  .metric { padding: 14px; }
  .metric-label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .metric-value { font-size: 22px; font-weight: 700; margin-top: 6px; }
  .positive { color: var(--green); } .negative { color: var(--red); } .neutral { color: var(--ink); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
  th { color: var(--muted); background: var(--panel); font-weight: 650; position: sticky; top: 0; }
  .table-scroll { max-height: 420px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  .empty { color: var(--muted); margin: 0; }
  .symbol-nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 18px; }
  .symbol-nav a { color: var(--accent); border: 1px solid var(--border); border-radius: 999px; padding: 6px 10px; text-decoration: none; background: white; font-size: 13px; }
  .note { color: var(--muted); font-size: 12px; margin-top: 8px; }
  footer { color: var(--muted); text-align: center; font-size: 12px; margin: 28px 0 8px; }
  @media (max-width: 920px) { main { padding: 16px; } .two { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>{{ title }}</h1>
    <div class="subtitle">
      Strategy: {{ strategy }} | Period: {{ start }} to {{ end }} | Symbols: {{ symbols }} | Benchmark: {{ benchmark }}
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
    <h2>Strategy Specification</h2>
    <div class="strategy-spec">
      <div>
        <p>{{ strategy_description }}</p>
        <ol class="rules">
          {% for rule in strategy_rules %}
          <li>{{ rule }}</li>
          {% endfor %}
        </ol>
      </div>
      <div class="table-scroll">{{ strategy_parameters_table }}</div>
    </div>
  </section>

  <section>
    <h2>Performance Overview</h2>
    {{ performance_chart }}
  </section>

  <section>
    <h2>Priority Trading Metrics</h2>
    <p class="metric-note">Strategy values are shown against benchmark and buy-and-hold components. Reading guide: {{ metric_guide_path }}</p>
    <div class="table-scroll">{{ priority_metrics_table }}</div>
  </section>

  <div class="grid two">
    <section>
      <h2>Exposure, Turnover, and Fee Drag</h2>
      {{ exposure_chart }}
    </section>
    <section>
      <h2>Symbol Attribution</h2>
      <div class="table-scroll">{{ symbol_table }}</div>
    </section>
  </div>

  <section>
    <h2>Strategy Diagnostics</h2>
    <div class="symbol-nav">
      {% for symbol in diagnostic_symbols %}
      <a href="#symbol-{{ symbol }}">{{ symbol }}</a>
      {% endfor %}
    </div>
    <p class="note">Default focus is {{ focus_symbol }}, selected by highest fill count. All symbols in the run are rendered below.</p>
  </section>

  {% for panel in symbol_panels %}
  <section id="symbol-{{ panel.symbol }}">
    <h2>{{ panel.symbol }} Diagnostics</h2>
    {{ panel.chart }}
  </section>
  {% endfor %}

  <div class="grid two">
    <section>
      <h2>Round-Trip Trades</h2>
      <div class="table-scroll">{{ trade_table }}</div>
    </section>
    <section>
      <h2>Fills</h2>
      <div class="table-scroll">{{ fill_table }}</div>
    </section>
  </div>

  <section>
    <h2>Full Trading Metric Catalog</h2>
    <p class="metric-note">Trade/execution-only metrics are n/a for buy-and-hold references.</p>
    <div class="table-scroll">{{ full_metrics_table }}</div>
  </section>

  <footer>Generated by QuantLab | {{ generated_at }}</footer>
</main>
</body>
</html>
"""


def _metric_cards(result: TradingBacktestResult) -> list[dict[str, str]]:
    m = result.metrics
    return [
        {"label": "Sharpe", "value": format_num(m.get("sharpe"), 3), "cls": metric_class(m.get("sharpe"))},
        {"label": "Sortino", "value": format_num(m.get("sortino"), 3), "cls": metric_class(m.get("sortino"))},
        {"label": "Calmar", "value": format_num(m.get("calmar"), 3), "cls": metric_class(m.get("calmar"))},
        {"label": "Info Ratio", "value": format_num(m.get("information_ratio"), 3), "cls": metric_class(m.get("information_ratio"))},
        {"label": "Alpha", "value": format_pct(m.get("alpha_pct"), 2, True), "cls": metric_class(m.get("alpha_pct"))},
        {"label": "Beta", "value": format_num(m.get("beta"), 2), "cls": "neutral"},
        {"label": "Max DD Duration", "value": f"{int(m.get('max_drawdown_duration_days', 0)):,}", "cls": metric_class(m.get("max_drawdown_duration_days"), False)},
        {"label": "Profit Factor", "value": format_num(m.get("trade_profit_factor"), 2), "cls": metric_class(m.get("trade_profit_factor"))},
        {"label": "Expectancy", "value": format_pct(m.get("expectancy_per_trade_pct"), 2, True), "cls": metric_class(m.get("expectancy_per_trade_pct"))},
        {"label": "Payoff", "value": format_num(m.get("payoff_ratio"), 2), "cls": metric_class(m.get("payoff_ratio"))},
        {"label": "Cost Drag", "value": format_pct(m.get("total_cost_drag_pct"), 2), "cls": metric_class(m.get("total_cost_drag_pct"), False)},
        {"label": "Whipsaws", "value": f"{int(m.get('whipsaw_count', 0)):,}", "cls": metric_class(m.get("whipsaw_count"), False)},
    ]


def _strategy_description(result: TradingBacktestResult) -> str:
    return result.config.strategy_description or "No strategy description was provided for this run."


def _strategy_rules(result: TradingBacktestResult) -> list[str]:
    return result.config.strategy_rules or ["No explicit strategy rules were provided for this run."]


def _strategy_parameters_table(result: TradingBacktestResult) -> str:
    params = result.config.strategy_parameters or {}
    rows = [{"parameter": key, "value": value} for key, value in params.items()]
    rows.extend([
        {"parameter": "execution_lag", "value": result.config.execution_lag},
        {"parameter": "fee_bps", "value": result.config.fee_bps},
        {"parameter": "price_col", "value": result.config.price_col},
        {"parameter": "universe", "value": result.config.universe or "custom"},
    ])
    return table_html(rows, [
        ("parameter", "Parameter"),
        ("value", "Value"),
    ], empty="No parameters")


def _performance_chart(result: TradingBacktestResult) -> str:
    eq = result.equity_curve
    ret = result.returns
    timestamps = eq["timestamp"].to_list()

    port = np.array(eq["portfolio_value"].to_list(), dtype=float)
    bench = np.array(eq["benchmark_value"].to_list(), dtype=float)
    dd = port / np.maximum.accumulate(port) - 1.0
    bench_dd = bench / np.maximum.accumulate(bench) - 1.0

    returns = np.array(ret["daily_return"].to_list(), dtype=float)
    bench_returns = np.array(ret["benchmark_return"].to_list(), dtype=float)
    roll_vol = np.full(len(returns), np.nan)
    roll_bench_vol = np.full(len(bench_returns), np.nan)
    window = min(126, max(20, len(returns) // 4)) if len(returns) >= 40 else 20
    if len(returns) >= window:
        for idx in range(window - 1, len(returns)):
            roll_vol[idx] = np.std(returns[idx - window + 1 : idx + 1], ddof=1) * np.sqrt(252)
            roll_bench_vol[idx] = np.std(bench_returns[idx - window + 1 : idx + 1], ddof=1) * np.sqrt(252)
    roll_sharpe = rolling_sharpe(returns, window=window, risk_free_rate=result.config.risk_free_rate)

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.42, 0.22, 0.18, 0.18],
        vertical_spacing=0.035,
        subplot_titles=("Equity", "Drawdown", f"Rolling Volatility ({window} bars)", f"Rolling Sharpe ({window} bars)"),
    )
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(port), name="Strategy", line=dict(color="#155eef", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(bench), name=result.config.benchmark, line=dict(color="#667085", width=1.4, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(dd), name="Strategy DD", line=dict(color="#b42318", width=1), fill="tozeroy", fillcolor="rgba(180,35,24,.16)"), row=2, col=1)
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(bench_dd), name="Benchmark DD", line=dict(color="#667085", width=1, dash="dash")), row=2, col=1)
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(roll_vol), name="Strategy Vol", line=dict(color="#b54708", width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(roll_bench_vol), name="Benchmark Vol", line=dict(color="#667085", width=1, dash="dash")), row=3, col=1)
    fig.add_trace(go.Scatter(x=timestamps, y=plot_values(roll_sharpe), name="Rolling Sharpe", line=dict(color="#067647", width=1.5)), row=4, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.update_yaxes(tickformat=".0%", row=3, col=1)
    style_figure(fig, height=720)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="trading-performance")


def _exposure_chart(result: TradingBacktestResult) -> str:
    ex = result.exposures
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.42, 0.28, 0.30], vertical_spacing=0.04)
    x = ex["timestamp"].to_list()
    fig.add_trace(go.Scatter(x=x, y=ex["gross_exposure"].to_list(), name="Gross", line=dict(color="#155eef")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ex["net_exposure"].to_list(), name="Net", line=dict(color="#667085")), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=ex["long_exposure"].to_list(), name="Long", line=dict(color="#067647")), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=ex["short_exposure"].to_list(), name="Short", line=dict(color="#b42318")), row=2, col=1)
    fig.add_trace(go.Bar(x=x, y=ex["turnover"].to_list(), name="Turnover", marker_color="#b54708"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=ex["fee_drag"].to_list(), name="Fee Drag", line=dict(color="#b42318", width=1)), row=3, col=1)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.update_yaxes(tickformat=".1%", row=3, col=1)
    style_figure(fig, height=540)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id="trading-exposure")


def _focus_symbol(result: TradingBacktestResult) -> str:
    if not result.symbol_pnl.is_empty():
        ranked = result.symbol_pnl.sort(["fill_count", "trade_count"], descending=True)
        if len(ranked):
            return str(ranked["symbol"][0])
    return result.config.symbols[0]


def _symbol_chart(result: TradingBacktestResult, symbol: str, focus: bool = False) -> str:
    prices = result.price_history.select(["timestamp", symbol])
    ind = result.indicators.get(symbol)
    fills = result.fills.filter(result.fills["symbol"] == symbol) if not result.fills.is_empty() else result.fills
    positions = result.positions.filter(result.positions["symbol"] == symbol) if not result.positions.is_empty() else result.positions
    signals = result.signals.filter(result.signals["symbol"] == symbol) if not result.signals.is_empty() else result.signals

    has_macd = ind is not None and "macd" in ind.columns and "macd_signal" in ind.columns
    has_rsi = ind is not None and "rsi" in ind.columns
    has_bb = ind is not None and "bb_upper" in ind.columns
    has_roc = ind is not None and "roc_5" in ind.columns
    rows = 2 + int(has_macd) + int(has_rsi) + int(has_roc)
    heights = [0.46, 0.16] + [0.38 / max(rows - 2, 1)] * (rows - 2)

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=0.035)
    x = prices["timestamp"].to_list()
    fig.add_trace(go.Scatter(x=x, y=prices[symbol].to_list(), name=f"{symbol} price", line=dict(color="#17202a", width=1.6)), row=1, col=1)

    if ind is not None:
        ix = ind["timestamp"].to_list()
        if has_bb:
            fig.add_trace(go.Scatter(x=ix, y=ind["bb_upper"].to_list(), name="Upper BB", line=dict(color="#667085", width=1, dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=ix, y=ind["bb_lower"].to_list(), name="Lower BB", line=dict(color="#667085", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(102,112,133,.08)"), row=1, col=1)
            fig.add_trace(go.Scatter(x=ix, y=ind["bb_mid"].to_list(), name="Mid BB", line=dict(color="#b54708", width=1, dash="dash")), row=1, col=1)

    if not signals.is_empty():
        signal_events = (
            signals.sort("timestamp")
            .with_columns(pl.col("signal").shift(1).fill_null(0.0).alias("previous_signal"))
            .filter(
                ((pl.col("signal") > 1e-8) & (pl.col("previous_signal") <= 1e-8))
                | ((pl.col("signal") < -1e-8) & (pl.col("previous_signal") >= -1e-8))
            )
            .join(prices.rename({symbol: "price"}), on="timestamp", how="inner")
        )
        long_signals = signal_events.filter(pl.col("signal") > 0)
        short_signals = signal_events.filter(pl.col("signal") < 0)
        if len(long_signals):
            fig.add_trace(go.Scatter(
                x=long_signals["timestamp"].to_list(),
                y=long_signals["price"].to_list(),
                mode="markers",
                name="Long signal",
                marker=dict(symbol="circle-open", color="#067647", size=11, line=dict(width=2)),
            ), row=1, col=1)
        if len(short_signals):
            fig.add_trace(go.Scatter(
                x=short_signals["timestamp"].to_list(),
                y=short_signals["price"].to_list(),
                mode="markers",
                name="Short signal",
                marker=dict(symbol="x-open", color="#b42318", size=11, line=dict(width=2)),
            ), row=1, col=1)

    if not fills.is_empty():
        buys = fills.filter(fills["side"] == "buy")
        sells = fills.filter(fills["side"] == "sell")
        if len(buys):
            fig.add_trace(go.Scatter(x=buys["timestamp"].to_list(), y=buys["fill_price"].to_list(), mode="markers", name="Buy fill", marker=dict(symbol="triangle-up", color="#067647", size=9)), row=1, col=1)
        if len(sells):
            fig.add_trace(go.Scatter(x=sells["timestamp"].to_list(), y=sells["fill_price"].to_list(), mode="markers", name="Sell fill", marker=dict(symbol="triangle-down", color="#b42318", size=9)), row=1, col=1)

    if not positions.is_empty():
        fig.add_trace(go.Scatter(x=positions["timestamp"].to_list(), y=positions["weight"].to_list(), name="Weight", line=dict(color="#155eef", width=1.2)), row=2, col=1)
        fig.update_yaxes(tickformat=".0%", row=2, col=1)

    row = 3
    if ind is not None and has_macd:
        hist = np.array(ind["macd"].to_list(), dtype=float) - np.array(ind["macd_signal"].to_list(), dtype=float)
        colors = ["#067647" if v >= 0 else "#b42318" for v in np.nan_to_num(hist)]
        fig.add_trace(go.Scatter(x=ind["timestamp"].to_list(), y=ind["macd"].to_list(), name="MACD", line=dict(color="#155eef")), row=row, col=1)
        fig.add_trace(go.Scatter(x=ind["timestamp"].to_list(), y=ind["macd_signal"].to_list(), name="Signal", line=dict(color="#b54708")), row=row, col=1)
        fig.add_trace(go.Bar(x=ind["timestamp"].to_list(), y=plot_values(hist), name="MACD Hist", marker_color=colors), row=row, col=1)
        row += 1
    if ind is not None and has_rsi:
        fig.add_trace(go.Scatter(x=ind["timestamp"].to_list(), y=ind["rsi"].to_list(), name="RSI", line=dict(color="#7a5af8")), row=row, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#b42318", row=row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#067647", row=row, col=1)
        row += 1
    if ind is not None and has_roc:
        fig.add_trace(go.Scatter(x=ind["timestamp"].to_list(), y=ind["roc_5"].to_list(), name="ROC", line=dict(color="#155eef")), row=row, col=1)
        fig.add_hline(y=0, line_dash="solid", line_color="#667085", row=row, col=1)

    style_figure(fig, height=680 if focus else 560)
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id=f"symbol-{symbol}-chart")


def _format_metric_value(row: dict) -> str:
    value = row.get("value")
    fmt = row.get("format")
    if value is None:
        return "n/a"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isinf(numeric):
        return "∞"
    if fmt == "pct":
        return format_pct(numeric, 2, signed=numeric > 0)
    if fmt == "int":
        return f"{int(round(numeric)):,}"
    if fmt == "bars":
        return f"{numeric:,.2f} bars" if numeric % 1 else f"{int(numeric):,} bars"
    if fmt == "currency":
        return f"${numeric:,.2f}"
    return format_num(numeric, 3)


def _metric_table(result: TradingBacktestResult, priority_only: bool) -> str:
    catalog = result.metrics.get("trading_metric_catalog", [])
    references = result.metrics.get("reference_metric_catalogs", {})
    reference_maps = {
        label: {item.get("key"): item for item in ref_catalog}
        for label, ref_catalog in references.items()
    }
    reference_labels = list(reference_maps.keys())
    rows = []
    for item in catalog:
        if priority_only and not item.get("priority"):
            continue
        value = item.get("value")
        cls = "neutral"
        if item.get("key") in {
            "max_drawdown_pct",
            "average_drawdown_pct",
            "current_drawdown_pct",
            "worst_day_pct",
            "worst_month_pct",
            "downside_vol_pct",
            "tracking_error_pct",
            "down_capture_pct",
            "max_drawdown_duration_days",
            "total_cost_drag_pct",
            "cost_per_trade",
            "total_turnover",
            "whipsaw_count",
        }:
            cls = metric_class(value, False)
        elif item.get("format") in {"pct", "num"}:
            cls = metric_class(value)
        rows.append({
            "rank": item.get("rank"),
            "metric": item.get("metric"),
            "strategy": (_format_metric_value(item), cls),
            **{
                f"ref_{idx}": _format_metric_value(reference_maps[label].get(item.get("key"), {}))
                for idx, label in enumerate(reference_labels)
            },
        })

    columns = [
        ("rank", "#"),
        ("metric", "Metric"),
        ("strategy", "Strategy"),
    ]
    columns.extend((f"ref_{idx}", label) for idx, label in enumerate(reference_labels))
    return table_html(rows, columns, empty="No trading metrics")


def _symbol_table(result: TradingBacktestResult) -> str:
    rows = []
    for row in result.symbol_pnl.sort("pnl_contribution", descending=True).to_dicts():
        pnl = row.get("pnl_contribution", 0.0) * 100
        rows.append({
            "symbol": row["symbol"],
            "pnl": (format_pct(pnl, 2, True), metric_class(pnl)),
            "trades": row["trade_count"],
            "fills": row["fill_count"],
            "hit_rate": format_pct(row["hit_rate"] * 100, 1),
            "avg_win": format_pct(row["average_win"] * 100, 2, True),
            "avg_loss": format_pct(row["average_loss"] * 100, 2, True),
            "avg_weight": format_pct(row["average_abs_weight"] * 100, 1),
        })
    return table_html(rows, [
        ("symbol", "Symbol"),
        ("pnl", "P&L Contribution"),
        ("trades", "Trades"),
        ("fills", "Fills"),
        ("hit_rate", "Hit Rate"),
        ("avg_win", "Avg Win"),
        ("avg_loss", "Avg Loss"),
        ("avg_weight", "Avg Abs Weight"),
    ])


def _trade_table(result: TradingBacktestResult) -> str:
    rows = []
    for row in result.trades.sort("exit_timestamp", descending=True).head(120).to_dicts():
        ret = row["gross_return"] * 100
        rows.append({
            "symbol": row["symbol"],
            "side": row["side"],
            "entry": str(row["entry_timestamp"])[:19],
            "exit": str(row["exit_timestamp"])[:19],
            "entry_price": f"${row['entry_price']:,.2f}",
            "exit_price": f"${row['exit_price']:,.2f}",
            "return": (format_pct(ret, 2, True), metric_class(ret)),
            "holding": row["holding_period_bars"],
            "reason": row["exit_reason"],
        })
    return table_html(rows, [
        ("symbol", "Symbol"),
        ("side", "Side"),
        ("entry", "Entry"),
        ("exit", "Exit"),
        ("entry_price", "Entry Price"),
        ("exit_price", "Exit Price"),
        ("return", "Gross Return"),
        ("holding", "Bars"),
        ("reason", "Exit"),
    ], empty="No completed round-trip trades")


def _fill_table(result: TradingBacktestResult) -> str:
    rows = []
    for row in result.fills.sort("timestamp", descending=True).head(160).to_dicts():
        rows.append({
            "timestamp": str(row["timestamp"])[:19],
            "symbol": row["symbol"],
            "side": row["side"],
            "price": f"${row['fill_price']:,.2f}",
            "weight": format_pct(row["fill_weight"] * 100, 2, True),
            "notional": f"${row['fill_notional']:,.0f}",
            "cost": f"${row['cost']:,.2f}",
        })
    return table_html(rows, [
        ("timestamp", "Timestamp"),
        ("symbol", "Symbol"),
        ("side", "Side"),
        ("price", "Fill Price"),
        ("weight", "Weight Delta"),
        ("notional", "Notional"),
        ("cost", "Cost"),
    ], empty="No fills")


def generate_trading_report(result: TradingBacktestResult, output_path: Path) -> Path:
    """Render an HTML trading report from a completed result object."""
    validate_report_inputs({
        "price_history": result.price_history,
        "equity_curve": result.equity_curve,
        "returns": result.returns,
        "positions": result.positions,
        "exposures": result.exposures,
    })

    focus = _focus_symbol(result)
    ordered_symbols = [focus] + [s for s in result.config.symbols if s != focus]
    symbol_panels = [
        {"symbol": sym, "chart": _symbol_chart(result, sym, focus=(sym == focus))}
        for sym in ordered_symbols
        if sym in result.price_history.columns
    ]

    html = Template(_TEMPLATE).render(
        plotly_cdn=PLOTLY_CDN,
        title=result.config.name,
        strategy=result.model_name,
        start=result.config.start,
        end=result.config.end,
        symbols=", ".join(result.config.symbols),
        benchmark=result.config.benchmark,
        metric_cards=_metric_cards(result),
        strategy_description=_strategy_description(result),
        strategy_rules=_strategy_rules(result),
        strategy_parameters_table=_strategy_parameters_table(result),
        performance_chart=_performance_chart(result),
        exposure_chart=_exposure_chart(result),
        priority_metrics_table=_metric_table(result, priority_only=True),
        full_metrics_table=_metric_table(result, priority_only=False),
        metric_guide_path="../../docs/trading_report_metrics.md",
        symbol_table=_symbol_table(result),
        diagnostic_symbols=ordered_symbols,
        focus_symbol=focus,
        symbol_panels=symbol_panels,
        trade_table=_trade_table(result),
        fill_table=_fill_table(result),
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
