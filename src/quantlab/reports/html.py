"""Shared HTML and Plotly helpers for static research reports."""

from __future__ import annotations

import html
import math
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.offline.offline import get_plotlyjs_version


PLOTLY_CDN = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"


def plot_values(values: Any) -> list[Any]:
    """Return JSON-safe plain values so reports do not rely on typed-array decoding."""
    arr = np.asarray(values, dtype=object)
    out: list[Any] = []
    for value in arr.tolist():
        if value is None:
            out.append(None)
            continue
        try:
            f_value = float(value)
        except (TypeError, ValueError):
            out.append(value)
            continue
        out.append(f_value if math.isfinite(f_value) else None)
    return out


def format_pct(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    prefix = "+" if signed else ""
    return f"{float(value):{prefix}.{digits}f}%"


def format_num(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def metric_class(value: float | None, positive_good: bool = True) -> str:
    if value is None:
        return "neutral"
    value = float(value)
    if value == 0:
        return "neutral"
    if positive_good:
        return "positive" if value > 0 else "negative"
    return "negative" if value > 0 else "positive"


def style_figure(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(color="#17202a", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=48, r=24, t=32, b=44),
        height=height,
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#e5e7eb", zerolinecolor="#d1d5db")
    fig.update_yaxes(gridcolor="#e5e7eb", zerolinecolor="#d1d5db")
    return fig


def table_html(rows: list[dict[str, Any]], columns: list[tuple[str, str]], empty: str = "No rows") -> str:
    if not rows:
        return f"<p class='empty'>{html.escape(empty)}</p>"
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            val = row.get(key, "")
            cls = ""
            if isinstance(val, tuple):
                val, cls = val
            class_attr = f" class='{html.escape(cls)}'" if cls else ""
            cells.append(f"<td{class_attr}>{html.escape(str(val))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def validate_report_inputs(required: dict[str, Any]) -> None:
    missing = [name for name, value in required.items() if value is None or (hasattr(value, "is_empty") and value.is_empty())]
    if missing:
        raise ValueError(f"Report cannot be generated; missing or empty artifacts: {', '.join(missing)}")


def rolling_sharpe(returns: np.ndarray, window: int = 126, risk_free_rate: float = 0.04) -> np.ndarray:
    out = np.full(len(returns), np.nan)
    if len(returns) < window:
        return out
    daily_rf = risk_free_rate / 252
    for idx in range(window - 1, len(returns)):
        r = returns[idx - window + 1 : idx + 1] - daily_rf
        std = np.std(r, ddof=1)
        if std > 0:
            out[idx] = np.mean(r) / std * np.sqrt(252)
    return out


def rolling_beta(returns: np.ndarray, benchmark_returns: np.ndarray, window: int = 126) -> np.ndarray:
    out = np.full(len(returns), np.nan)
    if len(returns) < window or len(returns) != len(benchmark_returns):
        return out
    for idx in range(window - 1, len(returns)):
        r = returns[idx - window + 1 : idx + 1]
        b = benchmark_returns[idx - window + 1 : idx + 1]
        var = np.var(b, ddof=1)
        if var > 0:
            out[idx] = np.cov(r, b)[0, 1] / var
    return out
