"""Shared helpers for expression-based indicators."""

from __future__ import annotations

import polars as pl

EPSILON = 1e-8


def as_expr(column: str | pl.Expr) -> pl.Expr:
    """Normalize a column name or existing expression to a Polars expression."""
    return pl.col(column) if isinstance(column, str) else column
