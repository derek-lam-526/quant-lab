from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from quantlab.trading_lab.backtest import run_active_backtest
from quantlab.trading_lab.report import generate_trading_report
from quantlab.trading_lab.strategies.base import TradingStrategy
from quantlab.trading_lab.strategies.bollinger_reversion import BollingerReversionStrategy
from quantlab.trading_lab.strategies.macd_rsi import MacdRsiStrategy
from quantlab.trading_lab.strategies.stat_arb import StatArbStrategy


def _timestamps(n: int) -> list[datetime]:
    start = datetime(2024, 1, 2)
    return [start + timedelta(days=i) for i in range(n)]


def _price_matrix(n: int = 90, symbols: tuple[str, ...] = ("SPY", "QQQ", "BND")) -> pl.DataFrame:
    ts = _timestamps(n)
    data = {"timestamp": ts}
    x = np.arange(n, dtype=float)
    for idx, sym in enumerate(symbols):
        data[sym] = (100 + idx * 12 + x * (0.18 + idx * 0.04) + np.sin(x / (4 + idx)) * (2 + idx)).tolist()
    return pl.DataFrame(data)


class AlternatingStrategy(TradingStrategy):
    @property
    def name(self) -> str:
        return "alternating_test"

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        symbols = [c for c in prices.columns if c != "timestamp"]
        rows = {"timestamp": prices["timestamp"]}
        for idx, sym in enumerate(symbols):
            vals = [1.0 if (i + idx) % 10 < 5 else -1.0 for i in range(len(prices))]
            rows[sym] = vals
        signals = pl.DataFrame(rows)
        indicators = {
            sym: prices.select(["timestamp", pl.col(sym).alias("price")])
            for sym in symbols
        }
        return signals, indicators


def _benchmark(prices: pl.DataFrame, symbol: str = "SPY") -> pl.DataFrame:
    return prices.select(["timestamp", pl.col(symbol).alias("benchmark_value")])


def test_active_backtest_saves_complete_artifacts(tmp_path):
    prices = _price_matrix()
    result = run_active_backtest(
        AlternatingStrategy(),
        prices,
        _benchmark(prices),
        run_name="Artifact Test",
        output_dir=tmp_path / "run",
    )

    expected = [
        "config.json",
        "metrics.json",
        "price_history.parquet",
        "equity_curve.parquet",
        "returns.parquet",
        "signals.parquet",
        "positions.parquet",
        "orders.parquet",
        "fills.parquet",
        "trades.parquet",
        "exposures.parquet",
        "costs.parquet",
        "symbol_pnl.parquet",
        "report.html",
    ]
    for name in expected:
        assert (tmp_path / "run" / name).exists(), name

    assert {"timestamp", "symbol", "weight", "price", "position_value"} <= set(result.positions.columns)
    assert {"timestamp", "gross_exposure", "net_exposure", "turnover", "fee_drag"} <= set(result.exposures.columns)
    assert {"order_id", "timestamp", "symbol", "side", "fill_price", "cost"} <= set(result.fills.columns)
    assert len(result.orders) == len(result.fills)
    assert len(result.metrics["trading_metric_catalog"]) == 50
    assert "reference_metric_catalogs" in result.metrics
    assert "Benchmark" in result.metrics["reference_metric_catalogs"]
    assert "SPY B&H" in result.metrics["reference_metric_catalogs"]
    for key in ["information_ratio", "trade_profit_factor", "expectancy_per_trade_pct", "signal_hit_rate_pct", "whipsaw_count"]:
        assert key in result.metrics
    assert result.config.strategy_description == ""
    assert result.config.strategy_rules == []
    assert result.config.strategy_parameters == {}


def test_trading_report_is_pure_renderer(monkeypatch, tmp_path):
    prices = _price_matrix()
    result = run_active_backtest(
        AlternatingStrategy(),
        prices,
        _benchmark(prices),
        run_name="Pure Render Test",
        output_dir=tmp_path / "run",
        generate_report=False,
    )

    class BrokenDataStore:
        def __init__(self, *args, **kwargs):
            raise AssertionError("report must not instantiate DataStore")

    monkeypatch.setattr("quantlab.qdata.storage.DataStore", BrokenDataStore)
    path = generate_trading_report(result, tmp_path / "report.html")
    html = path.read_text()
    assert "Strategy Specification" in html
    assert "No strategy description was provided" in html
    assert "Performance Overview" in html
    assert "Priority Trading Metrics" in html
    assert "Full Trading Metric Catalog" in html
    assert "Benchmark" in html
    assert "SPY B&amp;H" in html
    assert "What it diagnoses" not in html
    assert "../../docs/trading_report_metrics.md" in html
    assert "Exposure, Turnover, and Fee Drag" in html
    assert "Round-Trip Trades" in html
    assert "Signal Hit Rate" in html
    assert "Whipsaw Count" in html
    assert "Long signal" in html or "Short signal" in html
    assert "plotly-3.5.0.min.js" in html
    assert '"bdata"' not in html


def test_strategy_reports_render_expected_sections(tmp_path):
    prices = _price_matrix(120)
    strategies = [
        MacdRsiStrategy(allow_shorts=True),
        BollingerReversionStrategy(allow_shorts=True),
        StatArbStrategy(lookback=5, decile=0.34),
    ]

    for strategy in strategies:
        result = run_active_backtest(
            strategy,
            prices,
            _benchmark(prices),
            run_name=f"{strategy.name} Report Test",
            output_dir=tmp_path / strategy.name,
        )
        html = (tmp_path / strategy.name / "report.html").read_text()
        assert result.config.strategy in html
        assert "Strategy Specification" in html
        assert result.config.strategy_description in html
        assert result.config.strategy_rules
        assert result.config.strategy_parameters
        assert "Strategy Diagnostics" in html
        assert "Symbol Attribution" in html
        assert '"bdata"' not in html
