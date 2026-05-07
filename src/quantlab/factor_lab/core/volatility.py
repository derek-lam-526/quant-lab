from __future__ import annotations

import numpy as np
import polars as pl


def compute_volatility_score(prices: pl.DataFrame, lookback: int = 60, invert: bool = True) -> pl.DataFrame:
    """
    Compute cross-sectional volatility z-scores.
    If invert is True, lower volatility gets a higher (more positive) score (Low Volatility factor).
    """
    cols = [c for c in prices.columns if c != "timestamp"]
    
    from quantlab.indicators import rolling_volatility
    
    # Calculate rolling volatility
    exprs = [
        rolling_volatility(c, window=lookback, annualise=False).alias(c)
        for c in cols
    ]
    vol_df = prices.select(exprs)
    arr = vol_df.to_numpy().astype(float)
    
    means = np.nanmean(arr, axis=1, keepdims=True)
    stds = np.nanstd(arr, axis=1, ddof=1, keepdims=True)
    stds = np.where(stds == 0, 1e-8, stds)
    
    z_scores = (arr - means) / stds
    if invert:
        z_scores = -z_scores
        
    z_df = pl.DataFrame(z_scores, schema=cols, orient="row")
    return pl.concat([prices.select("timestamp"), z_df], how="horizontal")
