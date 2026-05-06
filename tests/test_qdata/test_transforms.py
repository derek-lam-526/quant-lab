"""Tests for data transforms (returns, SMA, drawdown)."""

import polars as pl
import pytest
from datetime import date

from quantlab.qdata.transforms import (
    compute_returns,
    compute_sma,
    compute_drawdown,
    build_price_matrix,
)


def _make_price_df(prices: list[float], symbol: str = "SPY") -> pl.DataFrame:
    """Helper: build a minimal bar DataFrame from a list of prices."""
    from datetime import timedelta
    n = len(prices)
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n)]
    return pl.DataFrame({
        "symbol": [symbol] * n,
        "timestamp": pl.Series(dates).cast(pl.Datetime),
        "adjusted_close": prices,
        "close": prices,
    })


class TestComputeReturns:
    def test_simple_return_calculated(self):
        df = _make_price_df([100.0, 110.0, 99.0, 108.9])
        result = compute_returns(df)
        assert "simple_return" in result.columns
        # Second bar: (110 - 100) / 100 = 0.10
        assert abs(result["simple_return"][1] - 0.10) < 1e-6

    def test_first_return_is_null(self):
        df = _make_price_df([100.0, 110.0, 99.0])
        result = compute_returns(df)
        assert result["simple_return"][0] is None

    def test_log_return_column_exists(self):
        df = _make_price_df([100.0, 110.0])
        result = compute_returns(df, method="log")
        assert "log_return" in result.columns


class TestComputeSMA:
    def test_sma_20_column_added(self):
        prices = [float(100 + i) for i in range(50)]
        df = _make_price_df(prices)
        result = compute_sma(df, windows=[20])
        assert "sma_20d" in result.columns

    def test_sma_value_correct(self):
        prices = [float(i + 1) for i in range(30)]  # 1..30
        df = _make_price_df(prices)
        result = compute_sma(df, windows=[10])
        # 10th sma at row 9 (0-indexed): avg of 1..10 = 5.5
        val = result["sma_10d"][9]
        assert val is not None
        assert abs(val - 5.5) < 1e-6


class TestComputeDrawdown:
    def test_drawdown_at_peak_is_zero(self):
        prices = [100.0, 110.0, 105.0, 112.0]
        df = _make_price_df(prices)
        result = compute_drawdown(df)
        # Peak bar (112.0) → drawdown = 0
        assert result["drawdown_from_peak"][-1] == pytest.approx(0.0, abs=1e-6)

    def test_drawdown_is_negative_after_drop(self):
        prices = [100.0, 90.0]
        df = _make_price_df(prices)
        result = compute_drawdown(df)
        # 90 / 100 - 1 = -0.10
        assert result["drawdown_from_peak"][1] == pytest.approx(-0.10, abs=1e-6)


class TestBuildPriceMatrix:
    def test_wide_format(self):
        df = pl.concat([
            _make_price_df([100.0, 101.0], symbol="SPY"),
            _make_price_df([50.0, 51.0], symbol="BND"),
        ])
        matrix = build_price_matrix(df)
        assert "SPY" in matrix.columns
        assert "BND" in matrix.columns
        assert "timestamp" in matrix.columns
