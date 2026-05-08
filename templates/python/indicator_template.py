"""Template for a custom Polars indicator.

Copy this function into the most relevant module in:
    src/quantlab/indicators/

Then export it from:
    src/quantlab/indicators/__init__.py
"""

from __future__ import annotations

import polars as pl

from quantlab.indicators._utils import EPSILON, as_expr


def custom_zscore(column: str | pl.Expr, window: int = 63) -> pl.Expr:
    """Rolling z-score indicator as a reusable Polars expression."""

    expr = as_expr(column)
    mean = expr.rolling_mean(window_size=window)
    std = expr.rolling_std(window_size=window)
    return (expr - mean) / (std + EPSILON)
