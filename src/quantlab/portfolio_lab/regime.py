"""
Regime detection and rule-based regime assignment for regime-aware portfolios.
"""

from __future__ import annotations

import logging
from typing import Callable, Any

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


class RegimeDetector:
    """
    Detects market regimes based on simple rules applied to price data.
    """

    def __init__(self, benchmark: str = "SPY"):
        self.benchmark = benchmark

    def get_regime(self, prices: pl.DataFrame) -> str:
        """
        Evaluate the current market regime at the end of the `prices` window.
        Returns a string identifier for the regime.
        """
        if self.benchmark not in prices.columns:
            logger.warning(f"[RegimeDetector] Benchmark {self.benchmark} not found. Defaulting to 'normal'.")
            return "normal"

        # Basic rule-based regime logic
        bench_prices = prices[self.benchmark].to_numpy()
        if len(bench_prices) < 200:
            return "normal"  # Not enough data for 200d SMA

        # 1. Trend: Is price above 200d SMA?
        sma_200 = np.mean(bench_prices[-200:])
        current_price = bench_prices[-1]
        trend_is_up = current_price >= sma_200

        # 2. Volatility: 20d volatility vs 1yr distribution
        returns = np.diff(bench_prices) / bench_prices[:-1]
        if len(returns) < 252:
            vol_is_high = False
        else:
            # 20d rolling vol for the last year
            import pandas as pd
            ret_series = pd.Series(returns[-252:])
            rolling_vols = ret_series.rolling(20).std() * np.sqrt(252)
            current_vol = rolling_vols.iloc[-1]
            vol_75th_pct = rolling_vols.quantile(0.75)
            vol_is_high = current_vol > vol_75th_pct

        if trend_is_up and not vol_is_high:
            return "bull_quiet"
        elif trend_is_up and vol_is_high:
            return "bull_volatile"
        elif not trend_is_up and not vol_is_high:
            return "bear_quiet"
        else:
            return "bear_volatile"
