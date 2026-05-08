"""Adapters from Polars factor panels to Alphalens-style factor data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.factor_lab.preprocessing import price_columns
from quantlab.factor_lab.schemas import FactorPanel, ForwardReturnPanel


def _date_quantiles(values: np.ndarray, quantiles: int) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    finite_idx = np.flatnonzero(np.isfinite(values))
    if len(finite_idx) < 2:
        return out
    order = finite_idx[np.argsort(values[finite_idx])]
    bucket_count = min(quantiles, len(order))
    for split_idx, bucket in enumerate(np.array_split(order, bucket_count)):
        q_idx = (
            1
            if bucket_count == 1
            else round(1 + split_idx * (quantiles - 1) / (bucket_count - 1))
        )
        out[bucket] = float(q_idx)
    return out


def build_alphalens_factor_data(
    panel: FactorPanel,
    forward_panel: ForwardReturnPanel,
    *,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Return an Alphalens-compatible clean factor DataFrame.

    The returned object follows the important shape produced by
    ``alphalens.utils.get_clean_factor_and_forward_returns``: a MultiIndex of
    ``date`` and ``asset`` with factor values, integer factor quantiles, and one
    forward-return column per horizon (for example, ``1D`` or ``21D``).
    """

    if quantiles < 2:
        raise ValueError("quantiles must be at least 2")

    score_df = panel.scores
    cols = price_columns(score_df)
    timestamps = pd.to_datetime(score_df["timestamp"].to_list())
    scores = score_df.select(cols).to_numpy().astype(float)
    quantile_arr = np.vstack([_date_quantiles(row, quantiles) for row in scores])

    records = []
    forward_arrays = {
        int(horizon): returns.select(cols).to_numpy().astype(float)
        for horizon, returns in forward_panel.horizons.items()
    }
    for row_idx, ts in enumerate(timestamps):
        for col_idx, asset in enumerate(cols):
            factor_value = scores[row_idx, col_idx]
            q_value = quantile_arr[row_idx, col_idx]
            if not np.isfinite(factor_value) or not np.isfinite(q_value):
                continue
            row = {
                "date": ts,
                "asset": asset,
                "factor": float(factor_value),
                "factor_quantile": int(q_value),
            }
            keep = True
            for horizon, values in forward_arrays.items():
                ret = values[row_idx, col_idx]
                if not np.isfinite(ret):
                    keep = False
                    break
                row[f"{horizon}D"] = float(ret)
            if keep:
                records.append(row)

    columns = ["factor", "factor_quantile"] + [f"{h}D" for h in sorted(forward_arrays)]
    if not records:
        return pd.DataFrame(columns=columns).rename_axis(index=["date", "asset"])
    return pd.DataFrame.from_records(records).set_index(["date", "asset"]).sort_index()
