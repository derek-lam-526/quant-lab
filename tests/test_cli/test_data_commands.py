from __future__ import annotations

from datetime import datetime

import polars as pl
from _pytest.monkeypatch import MonkeyPatch
from typer.testing import CliRunner

from quantlab.cli.data_commands import _group_update_starts, app
from quantlab.qdata.schemas import Timeframe

runner = CliRunner()


def _bars(symbols: list[str], timestamp: datetime) -> pl.DataFrame:
    rows = []
    for symbol in symbols:
        rows.append({
            "symbol": symbol,
            "timestamp": timestamp,
            "timeframe": "1d",
            "source": "yahoo",
            "feed": "yahoo",
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "adjusted_close": 100.5,
            "volume": 1_000,
            "vwap": None,
            "trade_count": None,
            "currency": "USD",
            "timezone": "America/New_York",
        })
    return pl.DataFrame(rows).with_columns(
        [
            pl.col("timestamp").cast(pl.Datetime("us")),
            pl.col("vwap").cast(pl.Float64),
            pl.col("trade_count").cast(pl.Int64),
        ]
    )


def test_data_update_help_exposes_incremental_options() -> None:
    result = runner.invoke(app, ["update", "--help"])

    assert result.exit_code == 0
    assert "--all-universes" in result.output
    assert "--since" in result.output
    assert "--start" in result.output


def test_group_update_starts_uses_latest_timestamp_per_symbol() -> None:
    existing = pl.concat(
        [
            _bars(["AAA"], datetime(2024, 1, 5)),
            _bars(["BBB"], datetime(2024, 1, 7)),
        ],
        how="vertical",
    )

    grouped, missing = _group_update_starts(
        existing,
        ["AAA", "BBB"],
        timeframe=Timeframe.DAY_1,
        since=None,
        fallback_start=None,
    )

    assert grouped == {"2024-01-05": ["AAA"], "2024-01-07": ["BBB"]}
    assert missing == []


def test_data_update_infers_existing_symbols_and_fetches_grouped_batches(
    monkeypatch: MonkeyPatch,
) -> None:
    existing = pl.concat(
        [
            _bars(["AAA"], datetime(2024, 1, 5)),
            _bars(["BBB"], datetime(2024, 1, 7)),
        ],
        how="vertical",
    )
    fetch_calls: list[tuple[list[str], str, str | None]] = []
    writes: list[pl.DataFrame] = []

    class FakeStore:
        def read_bars(
            self,
            layer: str,
            dataset: str,
            symbols: list[str] | None = None,
            source: str | None = None,
        ) -> pl.DataFrame:
            assert layer == "bronze"
            assert dataset == "bars"
            assert source == "yahoo"
            return existing

        def write_bars(self, df: pl.DataFrame, layer: str, dataset: str) -> None:
            writes.append(df)

    class FakeYahooSource:
        def fetch_daily_bars(
            self,
            symbols: list[str],
            start: str,
            end: str | None = None,
        ) -> pl.DataFrame:
            fetch_calls.append((symbols, str(start), end))
            ts = datetime.fromisoformat(str(start))
            return _bars(symbols, ts)

    monkeypatch.setattr("quantlab.cli.data_commands.DataStore", FakeStore)
    monkeypatch.setattr("quantlab.cli.data_commands.YahooDataSource", FakeYahooSource)

    result = runner.invoke(app, ["update", "--layer", "bronze"])

    assert result.exit_code == 0
    assert fetch_calls == [
        (["AAA"], "2024-01-05", None),
        (["BBB"], "2024-01-07", None),
    ]
    assert len(writes) == 1
    assert set(writes[0]["symbol"].unique().to_list()) == {"AAA", "BBB"}
