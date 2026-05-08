"""Template for a custom active trading strategy.

Copy this file to:
    src/quantlab/trading_lab/strategies/<your_strategy>.py

Then register it in:
    src/quantlab/trading_lab/strategies/__init__.py
    src/quantlab/cli/trading_commands.py
"""

from __future__ import annotations

from typing import Any

import polars as pl

from quantlab.indicators import rsi, sma
from quantlab.trading_lab.strategies.base import TradingStrategy


class CustomTrendRsiStrategy(TradingStrategy):
    """Example long/flat strategy using a moving-average trend filter and RSI."""

    def __init__(
        self,
        fast_window: int = 50,
        slow_window: int = 200,
        rsi_window: int = 14,
        min_rsi: float = 50.0,
        allow_shorts: bool = False,
    ) -> None:
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.rsi_window = rsi_window
        self.min_rsi = min_rsi
        self.allow_shorts = allow_shorts

    @property
    def name(self) -> str:
        return "custom_trend_rsi"

    @property
    def rules(self) -> list[str]:
        return [
            "Long when fast SMA is above slow SMA and RSI is above the threshold.",
            "Flat when the long condition is false.",
            "Optional short exposure when shorts are enabled and trend is negative.",
        ]

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "fast_window": self.fast_window,
            "slow_window": self.slow_window,
            "rsi_window": self.rsi_window,
            "min_rsi": self.min_rsi,
            "allow_shorts": self.allow_shorts,
        }

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        """Generate target allocation signals for each symbol column."""

        symbols = [column for column in prices.columns if column != "timestamp"]
        signal_exprs: list[pl.Expr] = []
        indicators: dict[str, pl.DataFrame] = {}

        for symbol in symbols:
            fast = sma(symbol, self.fast_window)
            slow = sma(symbol, self.slow_window)
            rsi_value = rsi(symbol, self.rsi_window)

            long_condition = (fast > slow) & (rsi_value > self.min_rsi)
            short_condition = (fast < slow) & (rsi_value < 100.0 - self.min_rsi)

            if self.allow_shorts:
                signal = (
                    pl.when(long_condition)
                    .then(1.0)
                    .when(short_condition)
                    .then(-1.0)
                    .otherwise(0.0)
                )
            else:
                signal = pl.when(long_condition).then(1.0).otherwise(0.0)

            signal_exprs.append(signal.alias(symbol))
            indicators[symbol] = prices.select(
                [
                    "timestamp",
                    pl.col(symbol).alias("price"),
                    fast.alias("fast_sma"),
                    slow.alias("slow_sma"),
                    rsi_value.alias("rsi"),
                ]
            )

        signals = prices.select(["timestamp"] + signal_exprs)
        return signals, indicators
