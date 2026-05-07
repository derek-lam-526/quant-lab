"""Shared preprocessing for cross-sectional factor panels."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import rankdata


def price_columns(df: pl.DataFrame) -> list[str]:
    """Return investable columns in a wide price/factor matrix."""

    return [c for c in df.columns if c != "timestamp"]


def winsorize_rows(values: np.ndarray, pct: float = 0.01) -> np.ndarray:
    """Winsorize each row by finite cross-sectional percentiles."""

    arr = values.astype(float, copy=True)
    if pct <= 0:
        return arr
    for idx in range(arr.shape[0]):
        row = arr[idx]
        finite = np.isfinite(row)
        if finite.sum() < 2:
            continue
        lo = np.nanpercentile(row[finite], pct * 100)
        hi = np.nanpercentile(row[finite], (1 - pct) * 100)
        row[finite] = np.clip(row[finite], lo, hi)
    return arr


def zscore_rows(values: np.ndarray, method: str = "standard") -> np.ndarray:
    """Compute cross-sectional row z-scores with NaN-aware handling."""

    arr = values.astype(float, copy=True)
    out = np.full_like(arr, np.nan, dtype=float)
    for idx in range(arr.shape[0]):
        row = arr[idx]
        finite = np.isfinite(row)
        if finite.sum() < 2:
            continue
        x = row[finite]
        if method == "rank":
            ranked = rankdata(x, method="average")
            x = (ranked - 1) / max(len(ranked) - 1, 1)
        mean = float(np.mean(x))
        std = float(np.std(x, ddof=1))
        if std <= 0 or not np.isfinite(std):
            out[idx, finite] = 0.0
        else:
            out[idx, finite] = (x - mean) / std
    return out


def preprocess_factor_frame(
    raw: pl.DataFrame,
    *,
    direction: str = "higher",
    transform: str = "identity",
    winsorize_pct: float = 0.01,
    zscore_method: str = "standard",
    volatility_scale: bool = False,
    scale_window: int = 60,
) -> pl.DataFrame:
    """Apply transform, direction, winsorization, and cross-sectional scoring."""

    cols = price_columns(raw)
    arr = raw.select(cols).to_numpy().astype(float)
    if transform == "log":
        arr = np.where(arr > 0, np.log(arr), np.nan)
    elif transform == "abs":
        arr = np.abs(arr)
    elif transform != "identity":
        raise ValueError(f"Unknown factor transform: {transform}")

    if direction == "lower":
        arr = -arr
    elif direction != "higher":
        raise ValueError("direction must be 'higher' or 'lower'")

    if volatility_scale:
        scale = np.full_like(arr, np.nan, dtype=float)
        for idx in range(scale_window - 1, arr.shape[0]):
            scale[idx] = np.nanstd(arr[idx - scale_window + 1 : idx + 1], axis=0, ddof=1)
        arr = arr / np.where(scale > 0, scale, np.nan)

    arr = winsorize_rows(arr, winsorize_pct)
    scored = zscore_rows(arr, zscore_method)
    return pl.concat(
        [raw.select("timestamp"), pl.DataFrame(scored, schema=cols, orient="row")],
        how="horizontal",
    )
