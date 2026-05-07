from __future__ import annotations

import polars as pl
import pytest

import quantlab.indicators as indicators
from quantlab.indicators import (
    adx,
    aroon,
    donchian_channels,
    keltner_channels,
    money_flow_index,
    on_balance_volume,
    rolling_vwap,
    rsi,
    true_range,
    wma,
)


def _ohlcv_frame() -> pl.DataFrame:
    return pl.DataFrame({
        "high": [11.0, 12.0, 13.0, 12.0, 14.0, 15.0],
        "low": [9.0, 10.0, 11.0, 10.0, 12.0, 13.0],
        "close": [10.0, 11.0, 12.0, 11.0, 13.0, 14.0],
        "volume": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
    })


def test_expanded_indicators_are_flat_exported() -> None:
    expected = {
        "wma",
        "donchian_channels",
        "keltner_channels",
        "adx",
        "aroon",
        "momentum",
        "williams_r",
        "commodity_channel_index",
        "true_strength_index",
        "true_range",
        "normalized_average_true_range",
        "downside_deviation",
        "ulcer_index",
        "on_balance_volume",
        "accumulation_distribution_line",
        "chaikin_money_flow",
        "money_flow_index",
        "rolling_vwap",
    }

    assert expected <= set(indicators.__all__)
    for name in expected:
        assert hasattr(indicators, name)


def test_wma_accepts_string_and_expr_inputs() -> None:
    df = _ohlcv_frame()

    result = df.select([
        wma("close", window=3).alias("from_name"),
        wma(pl.col("close") + 1, window=3).alias("from_expr"),
    ])

    assert result["from_name"].to_list()[:2] == [None, None]
    assert result["from_name"][2] == pytest.approx((10 + 11 * 2 + 12 * 3) / 6)
    assert result["from_expr"][2] == pytest.approx((11 + 12 * 2 + 13 * 3) / 6)


def test_expected_values_for_channel_volatility_and_volume_indicators() -> None:
    df = _ohlcv_frame()
    lower, mid, upper = donchian_channels("high", "low", window=3)

    result = df.select([
        lower.alias("donchian_lower"),
        mid.alias("donchian_mid"),
        upper.alias("donchian_upper"),
        true_range("high", "low", "close").alias("true_range"),
        rolling_vwap("close", "volume", window=3).alias("rolling_vwap"),
        on_balance_volume("close", "volume").alias("obv"),
    ])

    assert result["donchian_lower"][2] == pytest.approx(9.0)
    assert result["donchian_mid"][2] == pytest.approx(11.0)
    assert result["donchian_upper"][2] == pytest.approx(13.0)
    assert result["true_range"].to_list() == pytest.approx([2.0, 2.0, 2.0, 2.0, 3.0, 2.0])
    assert result["rolling_vwap"][2] == pytest.approx((10 * 100 + 11 * 200 + 12 * 300) / 600)
    assert result["obv"].to_list() == pytest.approx([0.0, 200.0, 500.0, 100.0, 600.0, 1200.0])


def test_oscillator_outputs_stay_in_expected_bounds() -> None:
    df = _ohlcv_frame()

    result = df.select([
        rsi("close", window=3).alias("rsi"),
        money_flow_index("high", "low", "close", "volume", window=3).alias("mfi"),
    ])

    for column in ("rsi", "mfi"):
        values = [value for value in result[column].to_list() if value is not None]
        assert values
        assert all(0.0 <= value <= 100.0 for value in values)


def test_multiline_indicators_return_expected_tuple_shapes() -> None:
    assert len(donchian_channels("high", "low", window=3)) == 3
    assert len(keltner_channels("high", "low", "close")) == 3
    assert len(adx("high", "low", "close")) == 3
    assert len(aroon("high", "low", window=3)) == 2


def test_indicators_work_in_lazy_queries() -> None:
    df = _ohlcv_frame()
    up, down = aroon("high", "low", window=3)

    result = df.lazy().select([
        wma(pl.col("close") + 1, window=3).alias("wma_expr"),
        up.alias("aroon_up"),
        down.alias("aroon_down"),
    ]).collect()

    assert result["wma_expr"][2] == pytest.approx((11 + 12 * 2 + 13 * 3) / 6)
    assert result["aroon_up"][2] == pytest.approx(100.0)
    assert result["aroon_down"][2] == pytest.approx(100 / 3)


def test_rolling_indicators_preserve_warmup_nulls() -> None:
    df = _ohlcv_frame()

    result = df.select([
        wma("close", window=3).alias("wma"),
        rolling_vwap("close", "volume", window=3).alias("vwap"),
    ])

    assert result["wma"].to_list()[:2] == [None, None]
    assert result["vwap"].to_list()[:2] == [None, None]
    assert result["wma"][2] is not None
    assert result["vwap"][2] is not None
