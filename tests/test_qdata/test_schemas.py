"""Tests for the data schemas."""

import pytest
from datetime import datetime, timezone

from quantlab.qdata.schemas import (
    Bar,
    AssetClass,
    DataFeed,
    DataSource,
    Timeframe,
    UniverseConfig,
)


class TestBarSchema:
    def _make_bar(self, **overrides) -> dict:
        defaults = dict(
            symbol="SPY",
            timestamp=datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc),
            timeframe=Timeframe.DAY_1,
            source=DataSource.YAHOO,
            feed=DataFeed.YAHOO,
            open=470.0,
            high=475.0,
            low=469.0,
            close=474.0,
            adjusted_close=474.0,
            volume=50_000_000,
        )
        defaults.update(overrides)
        return defaults

    def test_valid_bar(self):
        bar = Bar(**self._make_bar())
        assert bar.symbol == "SPY"
        assert bar.close == 474.0

    def test_negative_price_rejected(self):
        with pytest.raises(Exception):
            Bar(**self._make_bar(close=-1.0))

    def test_zero_price_rejected(self):
        with pytest.raises(Exception):
            Bar(**self._make_bar(open=0.0))

    def test_negative_volume_rejected(self):
        with pytest.raises(Exception):
            Bar(**self._make_bar(volume=-100))

    def test_optional_fields_none(self):
        bar = Bar(**self._make_bar(adjusted_close=None, vwap=None, trade_count=None))
        assert bar.adjusted_close is None
        assert bar.vwap is None


class TestUniverseConfig:
    def test_valid_universe(self):
        u = UniverseConfig(
            name="test",
            symbols=["SPY", "BND"],
            benchmark="SPY",
            start_date="2020-01-01",
        )
        assert len(u.symbols) == 2

    def test_symbols_uppercased(self):
        u = UniverseConfig(name="test", symbols=["spy", "bnd"], start_date="2020-01-01")
        assert u.symbols == ["SPY", "BND"]

    def test_empty_symbols_rejected(self):
        with pytest.raises(Exception):
            UniverseConfig(name="test", symbols=[], start_date="2020-01-01")
