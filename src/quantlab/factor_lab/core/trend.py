from __future__ import annotations

import numpy as np
import polars as pl


def compute_trend_score(prices: pl.DataFrame, fast: int = 50, slow: int = 200) -> pl.DataFrame:
    """
    Compute cross-sectional trend scores based on Fast SMA / Slow SMA - 1.
    """
    cols = [c for c in prices.columns if c != "timestamp"]
    
    from quantlab.indicators import sma
    
    exprs = [
        ((sma(c, fast) / sma(c, slow)) - 1).alias(c)
        for c in cols
    ]
    trend_df = prices.select(["timestamp"] + exprs)
    
    arr = trend_df.select(cols).to_numpy().astype(float)
    means = np.nanmean(arr, axis=1, keepdims=True)
    stds = np.nanstd(arr, axis=1, ddof=1, keepdims=True)
    stds = np.where(stds == 0, 1e-8, stds)
    
    z_scores = (arr - means) / stds
    z_df = pl.DataFrame(z_scores, schema=cols, orient="row")
    return pl.concat([prices.select("timestamp"), z_df], how="horizontal")
