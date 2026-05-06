"""Return and price transform computations."""

from __future__ import annotations

import polars as pl


def compute_returns(
    df: pl.DataFrame,
    price_col: str = "adjusted_close",
    method: str = "log",    # "log" | "simple"
) -> pl.DataFrame:
    """
    Compute per-symbol returns from a bar DataFrame.
    Adds 'return' and 'log_return' columns.
    """
    df = df.sort(["symbol", "timestamp"])

    if method == "log":
        df = df.with_columns([
            pl.col(price_col)
            .log()
            .diff()
            .over("symbol")
            .alias("log_return"),
            pl.col(price_col)
            .pct_change()
            .over("symbol")
            .alias("simple_return"),
        ])
    else:
        df = df.with_columns([
            pl.col(price_col)
            .pct_change()
            .over("symbol")
            .alias("simple_return"),
        ])

    return df


def compute_rolling_stats(
    df: pl.DataFrame,
    windows: list[int] = [20, 60, 252],
    return_col: str = "log_return",
) -> pl.DataFrame:
    """
    Add rolling volatility and rolling mean columns for given windows.
    e.g. vol_20d, vol_60d, vol_252d
    """
    df = df.sort(["symbol", "timestamp"])

    exprs = []
    for w in windows:
        exprs.extend([
            pl.col(return_col).rolling_std(window_size=w).over("symbol").alias(f"vol_{w}d"),
            pl.col(return_col).rolling_mean(window_size=w).over("symbol").alias(f"mean_{w}d"),
        ])

    return df.with_columns(exprs)


def compute_drawdown(
    df: pl.DataFrame,
    price_col: str = "adjusted_close",
) -> pl.DataFrame:
    """Compute running drawdown from peak for each symbol."""
    df = df.sort(["symbol", "timestamp"])

    return df.with_columns([
        (
            pl.col(price_col)
            / pl.col(price_col).cum_max().over("symbol")
            - 1
        ).alias("drawdown_from_peak")
    ])


def compute_sma(
    df: pl.DataFrame,
    price_col: str = "adjusted_close",
    windows: list[int] = [20, 50, 200],
) -> pl.DataFrame:
    """Add simple moving average columns for given windows."""
    df = df.sort(["symbol", "timestamp"])

    exprs = [
        pl.col(price_col)
        .rolling_mean(window_size=w)
        .over("symbol")
        .alias(f"sma_{w}d")
        for w in windows
    ]

    return df.with_columns(exprs)


def compute_realized_vol(
    df: pl.DataFrame,
    window: int = 20,
    annualize: bool = True,
    trading_days: int = 252,
    return_col: str = "log_return",
) -> pl.DataFrame:
    """Compute rolling realised volatility, optionally annualised."""
    df = df.sort(["symbol", "timestamp"])
    factor = trading_days**0.5 if annualize else 1.0

    return df.with_columns([
        (pl.col(return_col).rolling_std(window_size=window).over("symbol") * factor)
        .alias(f"realized_vol_{window}d")
    ])


def build_price_matrix(df: pl.DataFrame, price_col: str = "adjusted_close") -> pl.DataFrame:
    """
    Pivot from long (symbol, timestamp, price) to wide matrix.
    Output: timestamp | SPY | QQQ | BND | ...
    """
    return (
        df.select(["timestamp", "symbol", price_col])
        .pivot(index="timestamp", on="symbol", values=price_col)
        .sort("timestamp")
    )


def build_return_matrix(
    df: pl.DataFrame, return_col: str = "simple_return"
) -> pl.DataFrame:
    """Pivot returns from long to wide format."""
    return (
        df.select(["timestamp", "symbol", return_col])
        .pivot(index="timestamp", on="symbol", values=return_col)
        .sort("timestamp")
    )
