# QuantLab

Local quant research platform for portfolio construction, active trading strategy development, and risk simulation.

## Quick Start

```bash
# Activate conda environment
conda activate quant-lab

# Install the package
pip install -e ".[dev]"

# Copy and fill in your API keys
cp .env.example .env
# Edit .env → add your Alpaca API key/secret

# Verify installation
quantlab --version

# See all commands
quantlab --help
```

## Project Structure

```
quant-lab/
├── src/quantlab/
│   ├── cli/              # Typer CLI entry points
│   ├── qdata/            # Shared data layer (sources, storage, validation)
│   ├── portfolio_lab/    # Portfolio construction & backtesting  [Phase 2]
│   ├── trading_lab/      # Active strategy backtesting           [Phase 6]
│   ├── factor_lab/       # Factor analysis & attribution         [Phase 4]
│   ├── ml_lab/           # ML experiments                        [Phase 7]
│   └── risk_lab/         # Stress testing & Monte Carlo          [Phase 5]
├── configs/
│   ├── universes/        # Asset universe definitions (YAML)
│   ├── portfolio/        # Portfolio strategy configs
│   └── trading/          # Trading strategy configs
├── data/                 # Local Parquet data lake (gitignored)
│   ├── raw/              # Raw API responses
│   ├── bronze/           # Unified canonical bars
│   ├── silver/           # Cleaned bars, returns, prices
│   └── gold/             # Features, signals
├── runs/                 # Saved backtest results (gitignored)
├── notebooks/            # Exploratory research
└── tests/                # pytest test suite
```

## Data Commands

```bash
# Ingest Yahoo daily bars for core ETF universe
quantlab data ingest --universe core_etfs --source yahoo

# Ingest specific symbols
quantlab data ingest --symbols SPY,QQQ,BND,GLD --source yahoo --start 2010-01-01

# Ingest Alpaca intraday bars
quantlab data ingest --symbols SPY,QQQ --source alpaca --timeframe 15m --start 2024-01-01

# Check data coverage
quantlab data coverage --universe core_etfs

# Validate data quality
quantlab data validate --universe core_etfs

# Run SQL queries against the data lake
quantlab data query "SELECT symbol, COUNT(*) as bars FROM silver_bars GROUP BY symbol"

# List available universes
quantlab data universes
```

## Available Universes

| Name | Symbols | Description |
|------|---------|-------------|
| `core_etfs` | SPY, QQQ, BND, SGOV, GLD | Broad portfolio basket |
| `sector_etfs` | XLP, XLF, XLK, XLE, XLV, XLU, XLI, XLY, XLB, XLRE | All SPDR sector ETFs |
| `defensive_basket` | SPY, XLP, XLV, GLD, BND, SGOV | Defensive/risk-off research |

## Running Tests

```bash
pytest
pytest tests/test_qdata/ -v
```

## Indicator Library

QuantLab indicators are Polars expressions, so they can be aliased in eager or lazy
queries and reused across wide price matrices:

```python
import polars as pl
from quantlab.indicators import donchian_channels, rsi, rolling_vwap, wma

lower, mid, upper = donchian_channels("high", "low", window=20)

features = bars.lazy().select([
    "timestamp",
    wma("close", window=10).alias("wma_10"),
    rsi("close", window=14).alias("rsi_14"),
    rolling_vwap("close", "volume", window=20).alias("vwap_20"),
    lower.alias("donchian_lower_20"),
    mid.alias("donchian_mid_20"),
    upper.alias("donchian_upper_20"),
]).collect()
```

## Data Architecture

The data lake uses a **medallion architecture**:

| Layer | Path | Contents |
|-------|------|----------|
| Raw | `data/raw/` | Original API responses (never modified) |
| Bronze | `data/bronze/bars/` | Canonical schema bars, appended |
| Silver | `data/silver/` | Validated, returns, adjusted prices |
| Gold | `data/gold/` | Features, signals, backtest results |

All layers are queryable via DuckDB SQL using `quantlab data query`.

## Environment Variables

Copy `.env.example` → `.env` and fill in:

```
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
ALPACA_FEED=iex          # or "sip" for full market feed
```

## Documentation & Tutorials
If you are new to QuantLab, check out the comprehensive [Strategy Development Tutorial](TUTORIAL.md) to learn how to:
- Build cross-sectional Portfolio Allocation models
- Develop high-frequency Active Trading strategies using the native Indicator library
- Define custom Risk Stress Scenarios
- Expand the Monte Carlo Probabilistic Engine

## Development Roadmap

- [x] **Phase 1**: Data foundation (qdata, CLI, storage)
- [ ] **Phase 2**: Basic portfolio backtester
- [ ] **Phase 3**: Model-driven portfolio construction
- [ ] **Phase 4**: Factor lab
- [ ] **Phase 5**: Risk & Monte Carlo simulation lab
- [ ] **Phase 6**: Multi-asset trading lab
- [ ] **Phase 7**: ML lab
