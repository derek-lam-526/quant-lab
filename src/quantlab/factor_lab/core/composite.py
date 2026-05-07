from __future__ import annotations

import numpy as np
import polars as pl


def combine_factors(factor_dfs: list[pl.DataFrame], weights: list[float]) -> pl.DataFrame:
    """
    Combine multiple factor z-score dataframes into a single composite score.
    """
    if len(factor_dfs) != len(weights):
        raise ValueError("Number of factors must match number of weights")
        
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]
    
    cols = [c for c in factor_dfs[0].columns if c != "timestamp"]
    
    # Initialize composite array
    n_rows = len(factor_dfs[0])
    n_cols = len(cols)
    composite = np.zeros((n_rows, n_cols))
    
    for df, w in zip(factor_dfs, weights):
        arr = df.select(cols).to_numpy().astype(float)
        # Fill nan with 0 (average score) before adding
        arr = np.nan_to_num(arr, nan=0.0)
        composite += arr * w
        
    z_df = pl.DataFrame(composite, schema=cols, orient="row")
    return pl.concat([factor_dfs[0].select("timestamp"), z_df], how="horizontal")
