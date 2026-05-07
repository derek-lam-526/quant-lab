from __future__ import annotations

import pandas as pd

from quantlab.qdata.sources.yahoo import YahooDataSource


def _sample_yahoo_frame(columns: pd.MultiIndex) -> pd.DataFrame:
    return pd.DataFrame(
        [[100.0, 105.0, 99.0, 104.0, 103.0, 1_000_000]],
        index=pd.DatetimeIndex(["2024-01-02"]),
        columns=columns,
    )


def test_extract_symbol_handles_single_ticker_group_by_ticker_multiindex() -> None:
    raw = _sample_yahoo_frame(
        pd.MultiIndex.from_product(
            [["TSLA"],
             ["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
        )
    )

    extracted = YahooDataSource._extract_symbol(raw, "TSLA")

    assert extracted is not None
    assert list(extracted.columns) == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def test_extract_symbol_handles_price_by_ticker_multiindex() -> None:
    raw = _sample_yahoo_frame(
        pd.MultiIndex.from_product(
            [["Open", "High", "Low", "Close", "Adj Close", "Volume"], ["TSLA"]]
        )
    )

    extracted = YahooDataSource._extract_symbol(raw, "TSLA")

    assert extracted is not None
    assert list(extracted.columns) == ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def test_fetch_daily_bars_normalizes_single_ticker_multiindex(monkeypatch) -> None:
    raw = _sample_yahoo_frame(
        pd.MultiIndex.from_product(
            [["TSLA"],
             ["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
        )
    )

    def fake_download(**kwargs):
        assert kwargs["tickers"] == ["TSLA"]
        return raw

    monkeypatch.setattr("quantlab.qdata.sources.yahoo.yf.download", fake_download)

    bars = YahooDataSource().fetch_daily_bars(["TSLA"], "2024-01-01", "2024-01-03")

    assert bars.height == 1
    assert bars.row(0, named=True)["symbol"] == "TSLA"
    assert bars.row(0, named=True)["open"] == 100.0
    assert bars.row(0, named=True)["adjusted_close"] == 103.0
