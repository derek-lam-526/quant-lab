"""Asset-level constituent diagnostics for factor research runs."""

from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.factor_lab.preprocessing import price_columns
from quantlab.factor_lab.schemas import FactorPanel, ForwardReturnPanel


def build_factor_constituents(
    panel: FactorPanel,
    forward_panel: ForwardReturnPanel,
    *,
    quantiles: int = 5,
) -> pl.DataFrame:
    """Build a long asset-level table of score rank, quantile, and forward returns."""

    if quantiles < 2:
        raise ValueError("quantiles must be at least 2")

    score_df = panel.scores
    cols = price_columns(score_df)
    score_arr = score_df.select(cols).to_numpy().astype(float)
    timestamps = score_df["timestamp"].to_list()
    forward_arrays = {
        int(horizon): returns.select(cols).to_numpy().astype(float)
        for horizon, returns in forward_panel.horizons.items()
    }

    rows = []
    for row_idx, ts in enumerate(timestamps):
        scores = score_arr[row_idx]
        finite_idx = np.flatnonzero(np.isfinite(scores))
        if len(finite_idx) == 0:
            continue
        ranked = finite_idx[np.argsort(scores[finite_idx])[::-1]]
        n = len(ranked)
        rank_by_idx = {int(idx): rank for rank, idx in enumerate(ranked, 1)}
        bucket_count = min(quantiles, n)
        quantile_by_idx: dict[int, int] = {}
        for split_idx, bucket in enumerate(np.array_split(ranked[::-1], bucket_count)):
            quantile = (
                1
                if bucket_count == 1
                else round(1 + split_idx * (quantiles - 1) / (bucket_count - 1))
            )
            for col_idx in bucket:
                quantile_by_idx[int(col_idx)] = quantile

        for col_idx in finite_idx:
            rank = rank_by_idx[int(col_idx)]
            row = {
                "timestamp": ts,
                "factor": panel.spec.name,
                "asset": cols[col_idx],
                "score": float(scores[col_idx]),
                "rank": int(rank),
                "percentile": float(1.0 - ((rank - 1) / max(n - 1, 1))),
                "quantile": int(quantile_by_idx[int(col_idx)]),
            }
            for horizon, values in forward_arrays.items():
                value = values[row_idx, col_idx]
                row[f"{horizon}D"] = float(value) if np.isfinite(value) else None
            rows.append(row)

    if rows:
        return pl.DataFrame(rows).sort(["timestamp", "factor", "rank"])

    schema = {
        "timestamp": pl.Datetime,
        "factor": pl.Utf8,
        "asset": pl.Utf8,
        "score": pl.Float64,
        "rank": pl.Int64,
        "percentile": pl.Float64,
        "quantile": pl.Int64,
    }
    for horizon in sorted(forward_panel.horizons):
        schema[f"{horizon}D"] = pl.Float64
    return pl.DataFrame(schema=schema)
