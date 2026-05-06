from __future__ import annotations
import polars as pl
import numpy as np

from quantlab.trading_lab.strategies.base import TradingStrategy

class MacdRsiStrategy(TradingStrategy):
    """
    Active trading strategy using MACD crossover and RSI.
    Can be run on a single asset or multiple assets independently.
    - Long when MACD > Signal AND RSI < 70
    - Short when MACD < Signal AND RSI > 30 (if shorting enabled)
    """
    
    def __init__(self, allow_shorts: bool = False):
        self.allow_shorts = allow_shorts

    @property
    def name(self) -> str:
        return "macd_rsi"

    @property
    def description(self) -> str:
        return (
            "Multi-asset momentum strategy that uses MACD trend confirmation and RSI as an "
            "overbought/oversold filter. Signals are generated independently for each symbol."
        )

    @property
    def rules(self) -> list[str]:
        rules = [
            "Compute MACD with fast=12, slow=26, signal=9 for each asset.",
            "Compute 14-period RSI for each asset.",
            "Enter or hold long when MACD is above its signal line and RSI is below 70.",
        ]
        if self.allow_shorts:
            rules.append("Enter or hold short when MACD is below its signal line and RSI is above 30.")
        else:
            rules.append("Do not short; move to cash when the long condition is not met.")
        return rules

    @property
    def parameters(self) -> dict[str, object]:
        return {
            "allow_shorts": self.allow_shorts,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
            "rsi_window": 14,
            "rsi_long_ceiling": 70,
            "rsi_short_floor": 30,
        }

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        from quantlab.indicators import macd, rsi
        
        cols = [c for c in prices.columns if c != "timestamp"]
        
        exprs = []
        indicators = {}
        
        # To get the actual indicator values for plotting, we need to select them
        # Since doing it symbol-by-symbol is clearer for the dictionary output:
        for c in cols:
            macd_line, macd_sig = macd(c, fast=12, slow=26, signal=9)
            rsi_line = rsi(c, window=14)
            
            long_cond = (macd_line > macd_sig) & (rsi_line < 70)
            short_cond = (macd_line < macd_sig) & (rsi_line > 30)
            
            if self.allow_shorts:
                signal = pl.when(long_cond).then(1.0).when(short_cond).then(-1.0).otherwise(0.0)
            else:
                signal = pl.when(long_cond).then(1.0).otherwise(0.0)
                
            exprs.append(signal.alias(c))
            
            # Store indicators for dashboard
            ind_df = prices.select([
                "timestamp",
                pl.col(c).alias("price"),
                macd_line.alias("macd"),
                macd_sig.alias("macd_signal"),
                rsi_line.alias("rsi")
            ])
            indicators[c] = ind_df
            
        signals_df = prices.select(["timestamp"] + exprs)
        return signals_df, indicators
