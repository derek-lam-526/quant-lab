# Data Workflow Guide

This guide covers the standard QuantLab data loop:

1. Pick a universe or symbol list.
2. Ingest daily or intraday bars.
3. Validate quality.
4. Check coverage.
5. Query the lake before research or backtesting.

## 1. Start From A Universe

List the available predefined universes:

```bash
quantlab universes
```

A common starting point is `core_etfs`:

```bash
quantlab data ingest --universe core_etfs --source yahoo --start 2010-01-01
```

This writes bars into the local Parquet lake under `data/bronze/bars/`.

## 2. Ingest A Custom Symbol Set

If you want a custom basket instead of a universe config:

```bash
quantlab data ingest --symbols SPY,QQQ,BND,GLD --source yahoo --start 2015-01-01
```

You can also set an end date:

```bash
quantlab data ingest --symbols SPY,QQQ,BND,GLD --source yahoo --start 2015-01-01 --end 2024-12-31
```

## 3. Ingest Intraday Data

For intraday work, use Alpaca and a supported timeframe:

```bash
quantlab data ingest --symbols SPY,QQQ --source alpaca --timeframe 15m --start 2024-01-01
```

Make sure your `.env` contains valid Alpaca credentials first.

## 4. Write To Silver When You Want Derived Daily Fields

For daily workflows, ingesting into `silver` will compute returns and simple moving averages during ingestion:

```bash
quantlab data ingest --universe core_etfs --source yahoo --layer silver --start 2010-01-01
```

Use this when you want a cleaner research-ready daily layer instead of only the raw canonical bars in `bronze`.

## 5. Validate Data Quality

Run quality checks on a universe after ingestion:

```bash
quantlab data validate --universe core_etfs
```

Or validate a specific symbol list:

```bash
quantlab data validate --symbols SPY,QQQ,BND
```

This surfaces issues like:

- Duplicate timestamps
- Non-positive prices
- Bad OHLC relationships
- Abnormal single-bar returns
- Zero volume
- Wide bar spreads

## 6. Check Coverage Before Research

Coverage tells you whether you actually have the history range you think you have:

```bash
quantlab data coverage --universe core_etfs
```

If you are working from a custom list:

```bash
quantlab data coverage --symbols SPY,QQQ,BND,GLD
```

This is worth running before:

- Factor research
- Portfolio backtests
- Risk simulations
- Trading strategy runs

## 7. Refresh Existing Data Incrementally

For daily maintenance, use `update` instead of retyping the full ingest command.

Refresh everything already stored for the chosen source and timeframe:

```bash
quantlab data update
```

Refresh one universe:

```bash
quantlab data update --universe core_etfs
```

Refresh all configured universes at once:

```bash
quantlab data update --all-universes
```

Refresh a custom symbol list:

```bash
quantlab data update --symbols SPY,QQQ,BND,GLD
```

`update` uses the latest stored timestamp for each symbol and fetches forward from there, so it is designed for the everyday refresh loop.

If a symbol has no stored history yet, provide a fallback start date:

```bash
quantlab data update --symbols SPY,QQQ,TLT --start 2015-01-01
```

If you want to force every symbol to refresh from the same point in time:

```bash
quantlab data update --universe core_etfs --since 2024-01-01
```

## 8. Query The Lake Directly

Use SQL when you want a fast sanity check on stored data:

```bash
quantlab data query "SELECT symbol, COUNT(*) AS bars FROM bronze_bars GROUP BY symbol"
```

A few practical examples:

```bash
quantlab data query "SELECT symbol, MIN(timestamp) AS first_bar, MAX(timestamp) AS last_bar FROM bronze_bars GROUP BY symbol"
quantlab data query "SELECT symbol, COUNT(*) AS rows FROM silver_bars GROUP BY symbol"
quantlab data query "SELECT * FROM bronze_bars WHERE symbol='SPY' LIMIT 5"
```

## 9. A Typical Daily Research Prep Loop

This is a good default loop before factor or portfolio work:

```bash
quantlab data ingest --universe core_etfs --source yahoo --start 2010-01-01
quantlab data update --universe core_etfs
quantlab data validate --universe core_etfs
quantlab data coverage --universe core_etfs
quantlab data query "SELECT symbol, COUNT(*) AS bars FROM bronze_bars GROUP BY symbol"
```

## 10. A Typical Intraday Prep Loop

For short-horizon trading research:

```bash
quantlab data ingest --symbols SPY,QQQ --source alpaca --timeframe 15m --start 2024-01-01
quantlab data update --symbols SPY,QQQ --source alpaca --timeframe 15m
quantlab data validate --symbols SPY,QQQ
quantlab data coverage --symbols SPY,QQQ --timeframe 15m
```

## 11. Practical Notes

- Use `bronze` when you want the canonical source bars.
- Use `silver` when you want daily derived fields like returns and SMAs during ingestion.
- Use `update` for the everyday refresh loop once initial history is already in place.
- Re-run coverage checks whenever you add a benchmark or cash proxy symbol for a backtest.
- If a later workflow says a symbol is missing, the first place to look is `quantlab data coverage`.
