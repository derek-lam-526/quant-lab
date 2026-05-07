from __future__ import annotations

import numpy as np
import polars as pl


def compute_momentum_score(prices: pl.DataFrame, lookback: int = 252) -> pl.DataFrame:
    """
    Compute cross-sectional momentum z-scores (return over the lookback period).
    Returns a DataFrame of z-scores for each asset at each timestamp.
    """
    cols = [c for c in prices.columns if c != "timestamp"]
    
    from quantlab.indicators import rate_of_change
    
    # Calculate return over lookback window
    exprs = [
        rate_of_change(c, lookback).alias(c)
        for c in cols
    ]
    returns_df = prices.select(["timestamp"] + exprs)
    
    # Cross-sectional z-score row-wise
    arr = returns_df.select(cols).to_numpy().astype(float)
    
    means = np.nanmean(arr, axis=1, keepdims=True)
    stds = np.nanstd(arr, axis=1, ddof=1, keepdims=True)
    stds = np.where(stds == 0, 1e-8, stds)
    
    z_scores = (arr - means) / stds
    
    # Reconstruct dataframe
    z_df = pl.DataFrame(z_scores, schema=cols, orient="row")
    return pl.concat([returns_df.select("timestamp"), z_df], how="horizontal")
