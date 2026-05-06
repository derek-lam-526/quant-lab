from __future__ import annotations
import polars as pl
import numpy as np

from quantlab.trading_lab.strategies.base import TradingStrategy

class BollingerReversionStrategy(TradingStrategy):
    """
    Mean-reverting Bollinger Bands Strategy.
    - Long when Price < Lower Band
    - Short when Price > Upper Band
    - Exit when Price crosses Mid Band
    """
    
    def __init__(self, window: int = 20, num_std: float = 2.0, allow_shorts: bool = True):
        self.window = window
        self.num_std = num_std
        self.allow_shorts = allow_shorts

    @property
    def name(self) -> str:
        return "bollinger_reversion"

    @property
    def description(self) -> str:
        return (
            "Path-dependent mean-reversion strategy that buys weakness below the lower "
            "Bollinger Band, shorts strength above the upper band when allowed, and exits "
            "when price reverts to the middle band."
        )

    @property
    def rules(self) -> list[str]:
        rules = [
            f"Compute {self.window}-period Bollinger Bands using {self.num_std:g} standard deviations.",
            "Enter long from cash when price closes below the lower band.",
            "Exit a long position when price crosses above the middle band.",
        ]
        if self.allow_shorts:
            rules.extend([
                "Enter short from cash when price closes above the upper band.",
                "Exit a short position when price crosses below the middle band.",
            ])
        else:
            rules.append("Do not short; ignore upper-band short entries.")
        return rules

    @property
    def parameters(self) -> dict[str, object]:
        return {
            "window": self.window,
            "num_std": self.num_std,
            "allow_shorts": self.allow_shorts,
        }

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        from quantlab.indicators import bollinger_bands
        
        cols = [c for c in prices.columns if c != "timestamp"]
        
        exprs = []
        indicators = {}
        
        for c in cols:
            lower, mid, upper = bollinger_bands(c, self.window, self.num_std)
            
            p = pl.col(c)
            long_cond = p < lower
            short_cond = p > upper
            exit_long = p > mid
            exit_short = p < mid
            
            # Since signals represent target allocation per day, and this strategy is path-dependent 
            # (hold until exit), we need a state machine.
            # In Polars, path dependency is hard without a custom scan/fold, so we'll 
            # compute continuous signals based on conditions.
            
            # Let's simplify for vectorized: 
            # If price < lower -> 1.0
            # If price > mid and was 1.0 -> 0.0
            # This is tricky in pure Polars expressions without scan.
            # We will use cum_sum of triggers as a trick, or we can drop to numpy for state.
            
            # Numpy state machine for precise entry/exit
            pass
            
        # We will do it in numpy for all columns
        price_arr = prices.select(cols).to_numpy().astype(float)
        signals = np.zeros_like(price_arr)
        
        # We also need to compute bands to pass to numpy
        band_exprs = []
        for c in cols:
            lower, mid, upper = bollinger_bands(c, self.window, self.num_std)
            band_exprs.extend([
                lower.alias(f"{c}_lower"),
                mid.alias(f"{c}_mid"),
                upper.alias(f"{c}_upper")
            ])
            
        bands_df = prices.select(band_exprs)
        
        for i, c in enumerate(cols):
            p_arr = price_arr[:, i]
            l_arr = bands_df[f"{c}_lower"].to_numpy()
            m_arr = bands_df[f"{c}_mid"].to_numpy()
            u_arr = bands_df[f"{c}_upper"].to_numpy()
            
            pos = 0.0
            for t in range(len(p_arr)):
                if np.isnan(p_arr[t]) or np.isnan(l_arr[t]):
                    signals[t, i] = pos
                    continue
                    
                if pos == 0.0:
                    if p_arr[t] < l_arr[t]:
                        pos = 1.0
                    elif self.allow_shorts and p_arr[t] > u_arr[t]:
                        pos = -1.0
                elif pos == 1.0:
                    if p_arr[t] > m_arr[t]:
                        pos = 0.0
                elif pos == -1.0:
                    if p_arr[t] < m_arr[t]:
                        pos = 0.0
                        
                signals[t, i] = pos
                
            ind_df = prices.select([
                "timestamp",
                pl.col(c).alias("price")
            ]).with_columns([
                bands_df[f"{c}_upper"].alias("bb_upper"),
                bands_df[f"{c}_mid"].alias("bb_mid"),
                bands_df[f"{c}_lower"].alias("bb_lower")
            ])
            indicators[c] = ind_df
            
        signals_df = pl.DataFrame(signals, schema=cols, orient="row")
        signals_df = pl.concat([prices.select("timestamp"), signals_df], how="horizontal")
        
        return signals_df, indicators
