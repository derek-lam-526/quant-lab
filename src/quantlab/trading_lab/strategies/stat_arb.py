from __future__ import annotations
import polars as pl
import numpy as np

from quantlab.trading_lab.strategies.base import TradingStrategy

class StatArbStrategy(TradingStrategy):
    """
    Cross-sectional statistical arbitrage (Mean Reversion).
    Ranks the lookback-day returns of the universe.
    Goes long the bottom decile (losers) and short the top decile (winners).
    """
    
    def __init__(self, lookback: int = 5, decile: float = 0.1):
        self.lookback = lookback
        self.decile = decile

    @property
    def name(self) -> str:
        return "stat_arb_mr"

    @property
    def description(self) -> str:
        return (
            "Cross-sectional mean-reversion strategy that ranks assets by recent returns, "
            "buys the weakest assets, and shorts the strongest assets with equal long/short "
            "basket weights."
        )

    @property
    def rules(self) -> list[str]:
        pct = self.decile * 100
        return [
            f"Compute {self.lookback}-bar rate of change for every asset.",
            f"Rank the universe cross-sectionally at each timestamp.",
            f"Go long assets in the bottom {pct:g}% of recent returns.",
            f"Go short assets in the top {pct:g}% of recent returns.",
            "Equal-weight selected long and short baskets independently.",
        ]

    @property
    def parameters(self) -> dict[str, object]:
        return {
            "lookback": self.lookback,
            "decile": self.decile,
        }

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        from quantlab.indicators import rate_of_change
        
        cols = [c for c in prices.columns if c != "timestamp"]
        
        # 1. Compute ROC for all assets
        roc_exprs = [rate_of_change(c, self.lookback).alias(c) for c in cols]
        roc_df = prices.select(["timestamp"] + roc_exprs)
        
        arr = roc_df.select(cols).to_numpy().astype(float)
        
        # 2. Cross-sectional ranking
        signals = np.zeros_like(arr)
        
        for i in range(len(arr)):
            row = arr[i]
            # Ignore NaNs
            valid_mask = ~np.isnan(row)
            if not np.any(valid_mask):
                continue
                
            valid_vals = row[valid_mask]
            if len(valid_vals) < 2:
                continue
                
            lower_bound = np.percentile(valid_vals, self.decile * 100)
            upper_bound = np.percentile(valid_vals, (1 - self.decile) * 100)
            
            # Long losers
            long_mask = valid_mask & (row <= lower_bound)
            # Short winners
            short_mask = valid_mask & (row >= upper_bound)
            
            n_longs = np.sum(long_mask)
            n_shorts = np.sum(short_mask)
            
            # Equal weight allocated across longs/shorts
            if n_longs > 0:
                signals[i, long_mask] = 1.0 / n_longs
            if n_shorts > 0:
                signals[i, short_mask] = -1.0 / n_shorts
                
        signals_df = pl.DataFrame(signals, schema=cols, orient="row")
        signals_df = pl.concat([prices.select("timestamp"), signals_df], how="horizontal")
        
        # 3. Store indicators (Z-score or ROC)
        indicators = {}
        for c in cols:
            ind_df = prices.select([
                "timestamp",
                pl.col(c).alias("price"),
                roc_df[c].alias("roc_5")
            ])
            indicators[c] = ind_df
            
        return signals_df, indicators
