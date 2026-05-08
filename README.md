# QuantLab

QuantLab is a local quantitative research lab for market data ingestion, portfolio construction, factor research, risk simulation, and active trading backtests. It is built around a Typer CLI, a Parquet-backed data lake, and Polars-based indicator and transformation utilities.

## Quick Start

```bash
# Create or activate a Python 3.12 environment first
pip install -e ".[dev]"

# Optional: install the ML extras used by the factor and modeling labs
pip install -e ".[ml]"

# Copy API credentials if you plan to use Alpaca
cp .env.example .env

# Sanity check the CLI
quantlab --version
quantlab --help
```

If you only want the runtime dependencies, install `.` without the extra test and tooling packages.

## What's Included

- `data` for market data ingestion, validation, coverage checks, and DuckDB SQL queries.
- `portfolio` for cross-sectional allocation models and portfolio backtests.
- `factor` for factor screening, composite scoring, research, and optimization.
- `risk` for Monte Carlo simulation, stress testing, and regime-aware risk analysis.
- `trading` for event-driven active trading strategies and reporting.
- `indicators` for reusable Polars expression helpers.

## Project Layout

```
quant-lab/
|-- configs/
|   `-- universes/        # YAML universe definitions used by the CLI
|-- data/                 # Local Parquet data lake
|   |-- raw/              # Original vendor responses
|   |-- bronze/           # Canonical bar data
|   |-- silver/           # Cleaned bars, adjusted prices, and returns
|   `-- gold/             # Features, signals, and derived outputs
|-- docs/                 # Supporting reference docs
|-- runs/                 # Saved portfolio, factor, risk, and trading artifacts
|-- src/quantlab/
|   |-- cli/              # Top-level CLI and subcommand groups
|   |-- qdata/            # Data sources, storage, transforms, validation
|   |-- portfolio_lab/    # Portfolio backtesting and reporting
|   |-- factor_lab/       # Factor research and optimization
|   |-- risk_lab/         # Simulation, stress testing, scenarios
|   |-- trading_lab/      # Active trading strategies and backtesting
|   |-- indicators/       # Polars-based technical indicators
|   `-- reports/          # Shared reporting utilities
`-- tests/                # pytest suite
```

## CLI Overview

The CLI entry point is `quantlab`. Use `quantlab <group> --help` to inspect any subcommand group.

| Group | Purpose | Common commands |
|------|---------|-----------------|
| `data` | Ingest, validate, and query bars | `ingest`, `validate`, `coverage`, `query`, `universes` |
| `portfolio` | Backtest allocation models and inspect saved portfolio runs | `backtest`, `runs`, `report` |
| `factor` | Cross-sectional factor workflows | `screen`, `composite`, `research`, `optimize`, `report` |
| `risk` | Scenario analysis and Monte Carlo | `simulate`, `montecarlo`, `stress`, `regime` |
| `trading` | Active trading strategies | `run`, `runs`, `report` |
| `runs` | Cross-lab saved-run management | `prune`, `organize`, `organise` |

Examples:

```bash
quantlab data ingest --universe core_etfs --source yahoo
quantlab portfolio backtest --universe core_etfs --model risk_parity
quantlab factor research --universe sector_etfs
quantlab risk simulate --run <run-id>
quantlab trading run --strategy macd_rsi --universe core_etfs
```

## Data Workflow

QuantLab stores market data in a simple medallion-style layout:

| Layer | Path | Notes |
|------|------|------|
| Raw | `data/raw/` | Vendor responses preserved as received |
| Bronze | `data/bronze/` | Canonical bar schema used by the rest of the system |
| Silver | `data/silver/` | Cleaned bars, adjusted prices, and returns |
| Gold | `data/gold/` | Features, signals, and derived research outputs |

Typical commands:

```bash
# Load a configured universe from Yahoo Finance
quantlab data ingest --universe core_etfs --source yahoo

# Pull a custom symbol list
quantlab data ingest --symbols SPY,QQQ,BND,GLD --source yahoo --start 2010-01-01

# Pull intraday bars from Alpaca
quantlab data ingest --symbols SPY,QQQ --source alpaca --timeframe 15m --start 2024-01-01

# Check storage coverage and data quality
quantlab data coverage --universe core_etfs
quantlab data validate --universe core_etfs

# Query the lake directly
quantlab data query "SELECT symbol, COUNT(*) AS bars FROM bronze_bars GROUP BY symbol"
```

If you use Alpaca, populate `.env` from `.env.example` with your API credentials and feed selection.

## Universes

Universe definitions live in [configs/universes](configs/universes).

| Name | Symbols | Description |
|------|---------|-------------|
| `core_etfs` | SPY, QQQ, BND, SGOV, GLD | Broad equity, bond, gold, and cash-proxy basket |
| `sector_etfs` | XLP, XLF, XLK, XLE, XLV, XLU, XLI, XLY, XLB, XLRE | US sector rotation and factor research universe |
| `defensive_basket` | SPY, XLP, XLV, GLD, BND, SGOV | Defensive and risk-off research basket |
| `dji_constituents` | AAPL, AMGN, AMZN, AXP, BA, CAT, CRM, CSCO, CVX, DIS, GS, HD, HON, IBM, JNJ, JPM, KO, MCD, MMM, MRK, MSFT, NKE, NVDA, PG, SHW, TRV, UNH, V, VZ, WMT | Dow Jones Industrial Average constituent snapshot for blue-chip and cyclicals research |
| `sp500_large_cap_core` | AAPL, MSFT, NVDA, AMZN, GOOGL, GOOG, META, BRK.B, JPM, V, UNH, XOM, COST, PG, AVGO, MA, HD, LLY, MRK, ORCL, ABBV, KO, WMT, NFLX, CRM, ADBE, BAC, TMO, PEP, DIS | Curated S&P 500 mega-cap core for broad large-cap equity analysis |
| `qqq_growth_core` | AAPL, MSFT, NVDA, AMZN, META, GOOGL, GOOG, AVGO, COST, NFLX, ADBE, AMD, ORCL, QCOM, CSCO, INTC, ADP, AMAT, TXN, PANW, INTU, MELI, SNPS, NOW, LRCX, KLAC, ZS, MU, BKNG, ISRG | Curated Nasdaq-100 / QQQ growth core for innovation and momentum analysis |
| `equal_weight_index_proxies` | SPY, RSP, QQQ, QQEW, DIA, IWM, MDY, VUG, VTV, SCHD, IWF, IWD | ETF proxy basket for equal-weight and broad index comparison research |
| `size_factor_proxies` | IWM, IJR, IJT, MDY, IJH, VB, VO, SCHA, SCHM, VXF | ETF proxy basket for large-, mid-, and small-cap size analysis |
| `quality_dividend_proxies` | SCHD, VIG, DGRO, QUAL, USMV, VYM, DVY, HDV, NOBL, MTUM | ETF proxy basket for quality, dividend, and defensive factor research |

All universes specify a benchmark, start date, and Yahoo as the default source.

## Research Modules

QuantLab's packages are organized by workflow rather than by asset class:

- `portfolio_lab` contains allocation models such as equal weight, inverse volatility, risk parity, momentum, regime-aware, and multifactor portfolios.
- `factor_lab` provides momentum, low-volatility, and trend factor scoring, plus composite and walk-forward optimization flows.
- `risk_lab` runs historical stress scenarios and probabilistic simulations such as bootstrap, parametric, and copula-based paths.
- `trading_lab` contains active strategies such as MACD + RSI, statistical arbitrage, and Bollinger reversion.
- `indicators` exports Polars expression helpers like `sma`, `ema`, `rsi`, `bollinger_bands`, `donchian_channels`, and `rolling_vwap`.

Example indicator usage:

```python
import polars as pl
from quantlab.indicators import donchian_channels, rsi, rolling_vwap, sma

lower, mid, upper = donchian_channels("high", "low", window=20)

features = bars.lazy().select([
    "timestamp",
    sma("close", window=10).alias("sma_10"),
    rsi("close", window=14).alias("rsi_14"),
    rolling_vwap("close", "volume", window=20).alias("vwap_20"),
    lower.alias("donchian_lower_20"),
    mid.alias("donchian_mid_20"),
    upper.alias("donchian_upper_20"),
]).collect()
```

## Reports And Artifacts

Backtests and simulations save outputs under `runs/`. Portfolio runs write performance metrics and HTML reports, while risk and trading workflows write their own artifact bundles alongside the saved run directory.

If you need to interpret trading tear sheets, start with [docs/trading_report_metrics.md](docs/trading_report_metrics.md).

## Testing

```bash
pytest
pytest tests/test_qdata/ -v
pytest tests/test_portfolio_lab/ -v
```

## Further Reading

- [TUTORIAL.md](TUTORIAL.md) for a deeper walkthrough of portfolio and trading strategy development.
- [docs/trading_report_metrics.md](docs/trading_report_metrics.md) for a guide to interpreting trading reports.
