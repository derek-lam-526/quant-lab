# QuantLab

QuantLab is a local quantitative research platform for market data ingestion, portfolio construction, factor and alpha research, risk simulation, and active trading backtests. The primary user interface is the `quantlab` command-line app, implemented with Typer.

## Project Overview

QuantLab helps researchers and developers run repeatable local quant workflows:

- Ingest OHLCV market data from Yahoo Finance or Alpaca into a local Parquet data lake.
- Validate, inspect, and query stored data with DuckDB SQL.
- Run portfolio allocation backtests with multiple allocation models and policy constraints.
- Screen, evaluate, and optimize cross-sectional factors.
- Run end-to-end alpha experiments from YAML configuration files.
- Run risk simulations, Monte Carlo tests, historical stress tests, and regime simulations on saved portfolio runs.
- Run active trading strategy backtests and generate saved reports.

Intended users are quant researchers, systematic trading developers, and technically comfortable investors who want a local, CLI-first research environment.

This README is intentionally both a user guide and a developer note. QuantLab is a research codebase, so users are expected to run the CLI, inspect saved artifacts, and often edit Python directly to add custom factors, allocation models, trading strategies, or risk methods.

## Installation

### Requirements

- Python `>=3.12`
- A shell environment with access to `pip`
- Optional Alpaca API credentials for Alpaca data ingestion

### Dependencies

Runtime dependencies are declared in `pyproject.toml` and include:

- Data and storage: `polars`, `duckdb`, `pyarrow`
- Validation/config: `pydantic`, `pydantic-settings`, `pyyaml`, `python-dotenv`
- CLI/output: `typer`, `rich`
- Data sources: `yfinance`, `alpaca-py`
- Quant/statistics: `numpy`, `pandas`, `scipy`, `cvxpy`, `statsmodels`, `arch`, `pandas-market-calendars`
- Reporting: `plotly`, `jinja2`, `kaleido`
- Notebooks: `jupyter`

Optional extras:

- `.[dev]`: `pytest`, `pytest-cov`, `pandera[polars]`, `ruff`, `mypy`, `ipykernel`
- `.[ml]`: `scikit-learn`, `xgboost`, `lightgbm`, `hmmlearn`

### Setup With Conda

The maintainer uses Conda, so this is the recommended local setup path:

```bash
conda create -n quantlab python=3.12
conda activate quantlab
python -m pip install -e ".[dev]"
```

Install optional ML packages in the same environment:

```bash
python -m pip install -e ".[ml]"
```

### Setup With `uv`

`uv` is also a good fit for this project because dependencies are declared in `pyproject.toml`:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Install runtime dependencies only:

```bash
uv pip install -e .
```

### Setup With `venv` And `pip`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Install only runtime dependencies:

```bash
pip install -e .
```

Install optional ML packages:

```bash
pip install -e ".[ml]"
```

Configure environment variables when using Alpaca:

```bash
cp .env.example .env
# Edit .env and set ALPACA_API_KEY and ALPACA_SECRET_KEY
```

Sanity-check the CLI:

```bash
quantlab --version
quantlab --help
```

## Quick Start

List predefined universes:

```bash
quantlab universes
```

Ingest daily data from Yahoo Finance:

```bash
quantlab data ingest --universe core_etfs --source yahoo --start 2010-01-01
```

Check stored data coverage:

```bash
quantlab data coverage --universe core_etfs
```

Run a portfolio backtest:

```bash
quantlab portfolio backtest --universe core_etfs --model risk_parity
```

Expected terminal output includes a Rich panel with the run name and period, a metrics table comparing the strategy to the benchmark, and paths like:

```text
Run saved to: runs/portfolio/<run-id>
Report: runs/portfolio/<run-id>/report.html
```

List saved runs and use the compact short ID for follow-up commands:

```bash
quantlab portfolio runs
quantlab risk simulate --run p-k9x2m
quantlab runs open p-k9x2m
```

Run factor research:

```bash
quantlab factor research --universe sector_etfs --factors momentum,low_vol,trend
```

Create and run an alpha experiment:

```bash
quantlab alpha init --universe sector_etfs --output configs/alpha/my_alpha.yaml
quantlab alpha validate --config configs/alpha/my_alpha.yaml
quantlab alpha data-check --config configs/alpha/my_alpha.yaml
quantlab alpha run --config configs/alpha/my_alpha.yaml
```

Run an active trading backtest:

```bash
quantlab trading run --strategy macd_rsi --universe core_etfs
```

Run risk simulation on a saved portfolio run:

```bash
quantlab portfolio runs
quantlab risk simulate --run <portfolio-run-id>
```

## CLI Reference

Main command:

```bash
quantlab [OPTIONS] COMMAND [ARGS]...
```

Global options:

| Option | Type | Default | Description |
|---|---:|---:|---|
| `--version`, `-v` | boolean | `false` | Show QuantLab version and exit. |
| `--verbose` | boolean | `false` | Enable debug logging via `logging.basicConfig`. |
| `--help` | boolean | `false` | Show help. |

Top-level commands:

| Command | Purpose |
|---|---|
| `quantlab universes` | List available universe YAML configs. |
| `quantlab data` | Data ingestion, validation, coverage, and SQL queries. |
| `quantlab alpha` | End-to-end alpha research workflows. |
| `quantlab portfolio` | Portfolio backtesting and construction. |
| `quantlab factor` | Factor screening, research, optimization, and reports. |
| `quantlab risk` | Risk simulation, Monte Carlo, stress tests, and regimes. |
| `quantlab trading` | Active trading strategy backtests and reports. |
| `quantlab runs` | Cross-lab run artifact cleanup and organization. |

### `quantlab data`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `data ingest` | Either `--symbols` or `--universe` | `--source yahoo`, `--timeframe 1d`, `--start 2010-01-01`, `--end`, `--skip-validation`, `--layer bronze` | `quantlab data ingest --universe core_etfs --source yahoo` |
| `data update` | Optional target; uses stored symbols if omitted | `--symbols`, `--universe`, `--all-universes`, `--source yahoo`, `--timeframe 1d`, `--start`, `--since`, `--end`, `--skip-validation`, `--layer bronze` | `quantlab data update --universe core_etfs` |
| `data validate` | None | `--universe`, `--symbols`, `--layer bronze` | `quantlab data validate --symbols SPY,QQQ` |
| `data coverage` | None | `--universe`, `--symbols`, `--layer bronze`, `--timeframe 1d` | `quantlab data coverage --universe core_etfs` |
| `data query` | `SQL` positional argument | `--limit 20` | `quantlab data query "SELECT symbol, COUNT(*) FROM bronze_bars GROUP BY symbol"` |
| `data universes` | None | None | `quantlab data universes` |

Allowed data sources: `yahoo`, `alpaca`.

Allowed timeframes from `Timeframe`: `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`, `1w`. Alpaca supports `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`; Yahoo intraday code supports `1m`, `5m`, `15m`, `30m`, `1h`, and daily via `1d`.

### `quantlab portfolio`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `portfolio backtest` | Either `--symbols` or `--universe` | `--model equal_weight`, `--weights`, `--factor-weights`, `--start 2015-01-01`, `--end`, `--capital 100000`, `--rebalance monthly`, `--slippage 5`, `--lookback 120`, `--benchmark`, `--no-report`, `--layer bronze` | `quantlab portfolio backtest --universe core_etfs --model risk_parity` |
| `portfolio sweep` | Either `--symbols` or `--universe` | `--models equal_weight,inverse_vol,risk_parity,momentum`, `--lookbacks 63,126,252`, `--rebalances monthly,quarterly`, `--slippages 5`, `--train-window 756`, `--test-window 252` | `quantlab portfolio sweep --universe core_etfs` |
| `portfolio runs` | None | `--limit 50`, `--filter`, `--sort date`, `--asc` | `quantlab portfolio runs --sort sharpe` |
| `portfolio constituents` | `--run` | `--date latest`, `--limit 25` | `quantlab portfolio constituents --run <run-id>` |
| `portfolio report` | `--run` | `--open` | `quantlab portfolio report --run <run-id> --open` |

Allowed portfolio models from the implementation: `equal_weight`, `fixed_weight`, `inverse_vol`, `min_variance`, `risk_parity`, `momentum`, `momentum_trend`, `risk_parity_voltarget`, `regime_aware`, `multifactor`.

`risk_parity_voltarget` is supported by the code even though it is not currently listed in the CLI help string. It wraps risk parity in a volatility-targeting model.

### `quantlab factor`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `factor screen` | `--universe` | `--factor momentum`, `--lookback 252`, `--top-k 10`, `--layer bronze` | `quantlab factor screen --universe sector_etfs --factor low_vol` |
| `factor composite` | `--universe` | `--top-k 10`, `--layer bronze` | `quantlab factor composite --universe sector_etfs` |
| `factor run` | `--universe` or `--config` | CLI values override YAML values in code for fields passed explicitly; supports `--factors`, `--horizons`, `--lookback`, `--quantiles`, `--winsorize-pct`, `--zscore-method`, `--cost-bps`, `--optimize`, `--objective`, `--walk-forward`, `--layer`, `--no-report` | `quantlab factor run --config configs/factor.yaml --optimize` |
| `factor research` | `--universe` | `--factors momentum,low_vol,trend`, `--horizons 21,63,126`, `--lookback 252`, `--quantiles 5`, `--winsorize-pct 0.01`, `--zscore-method standard`, `--cost-bps 0`, `--no-report` | `quantlab factor research --universe sector_etfs` |
| `factor optimize` | `--universe` | Same research options plus `--objective robust`, `--walk-forward 756:252` | `quantlab factor optimize --universe sector_etfs --cost-bps 5` |
| `factor runs` | None | `--limit 50`, `--filter`, `--sort date`, `--asc` | `quantlab factor runs` |
| `factor constituents` | `--run` | `--factor`, `--date latest`, `--quantile top`, `--limit 25` | `quantlab factor constituents --run <run-id> --quantile top` |
| `factor report` | `--run` | `--open` | `quantlab factor report --run <run-id> --open` |

Registered factor names: `momentum`, `low_vol`, `trend`, `short_reversal`, `downside_vol`, `drawdown_recovery`, `relative_strength`, `beta`, `correlation`, `carry`.

The quick `factor screen` command accepts only `momentum`, `low_vol`, or `trend`.

### `quantlab alpha`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `alpha init` | `--universe` unless `--interactive` | `--output alpha.yaml`, `--name`, `--template balanced_rotation`, `--factors momentum,low_vol,trend`, `--bucket-method long_only_top_k`, `--risk-method stationary_bootstrap`, `--interactive`, `--force` | `quantlab alpha init --universe sector_etfs --output configs/alpha/sector_rotation.yaml` |
| `alpha wizard` | None | `--universe`, `--output alpha.yaml`, `--name`, `--template balanced_rotation`, `--force` | `quantlab alpha wizard --output configs/alpha/new_alpha.yaml` |
| `alpha data-check` | `--config` | None | `quantlab alpha data-check --config configs/alpha/sector_rotation.yaml` |
| `alpha options` | Optional category positional argument | `--format table` | `quantlab alpha options bucket-policy --format yaml` |
| `alpha validate` | `--config` | None | `quantlab alpha validate --config configs/alpha/sector_rotation.yaml` |
| `alpha schema` | None | `--output docs/alpha_config.schema.json` | `quantlab alpha schema` |
| `alpha run` | `--config` | `--no-report` | `quantlab alpha run --config configs/alpha/sector_rotation.yaml` |
| `alpha compare` | None | `--limit 20`, `--filter`, `--universe`, `--method`, `--passed`, `--approved`, `--with-report`, `--sort date`, `--asc` | `quantlab alpha compare --passed --sort sharpe` |
| `alpha inspect` | `--run` | `--view bucket`, `--date latest`, `--date-mode asof`, `--symbol`, `--factor`, `--selected-only`, `--limit 25` | `quantlab alpha inspect --run <run-id> --view scores` |
| `alpha report` | `--run` | `--open` | `quantlab alpha report --run <run-id> --open` |
| `alpha promote` | `--run` | None | `quantlab alpha promote --run <run-id>` |

Alpha templates: `balanced_rotation`, `broad_softmax`, `concentrated_top_k`, `long_short_research`.

Alpha option categories: `all`, `bucket-policy`, `factors`, `risk`, `misc`.

Alpha option output formats: `table`, `yaml`, `json`.

### `quantlab risk`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `risk simulate` | `--run` | `--method stationary_bootstrap`, `--mode auto`, `--sims 1000`, `--seed`, `--block-size 20`, `--sample-paths 20`, `--no-report` | `quantlab risk simulate --run <portfolio-run-id> --method block_bootstrap` |
| `risk montecarlo` | `--run` | `--method permutation`, `--sims 1000` | `quantlab risk montecarlo --run <portfolio-run-id> --method normal` |
| `risk stress` | `--run` | `--scenario gfc`, `--shock -0.20` | `quantlab risk stress --run <portfolio-run-id> --scenario covid` |
| `risk regime` | `--run` | `--sims 1000`, `--duration 252` | `quantlab risk regime --run <portfolio-run-id>` |

Risk `simulate` methods: `bootstrap`, `block_bootstrap`, `stationary_bootstrap`, `permutation`, `normal`, `t`, `gaussian_copula`, `t_copula`, `garch`, `heston`, `regime`.

Risk `simulate` modes: `auto`, `replay`, `returns`.

Legacy `montecarlo` methods: `permutation`, `bootstrap`, `block_bootstrap`, `normal`, `t`, `copula`.

Stress scenarios from the CLI help: `gfc`, `covid`, `dot_com`, `black_monday`, `euro_debt`, `rate_shock`, `synthetic`.

### `quantlab trading`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `trading run` | Either `--symbols` or `--universe` | `--strategy macd_rsi`, `--shorts`, `--name "Active Trading Run"`, `--start 2010-01-01`, `--layer bronze`, `--price-col adjusted_close`, `--benchmark SPY`, `--fee-bps 5`, `--execution-lag 1` | `quantlab trading run --strategy bollinger --symbols SPY,QQQ` |
| `trading runs` | None | `--limit 50`, `--filter`, `--sort date`, `--asc` | `quantlab trading runs --sort sharpe` |
| `trading report` | `--run` | `--open` | `quantlab trading report --run <run-id> --open` |

Trading strategies: `macd_rsi`, `stat_arb`, `bollinger`.

### `quantlab runs`

| Command | Required arguments | Key options | Example |
|---|---|---|---|
| `runs prune` | None | `--keep 20`, `--lab all`, `--yes` | `quantlab runs prune --lab portfolio --keep 20` |
| `runs open` | Run id, short id, partial id, or path | `--lab auto`, `--path-only` | `quantlab runs open p-k9x2m` |
| `runs organize` | None | `--yes` | `quantlab runs organize` |
| `runs organise` | None | `--yes` | `quantlab runs organise --yes` |

`runs prune` is dry-run by default. Add `--yes` to delete old run folders.

Run tables show both the full run directory name and a compact short handle. Short handles use the lab prefix plus a five-character base36 hash:

| Lab | Prefix | Example |
|---|---:|---|
| Portfolio | `p` | `p-k9x2m` |
| Factor | `f` | `f-4zd8q` |
| Trading | `t` | `t-3ab91` |
| Alpha | `a` | `a-m72qx` |

The full run directory name remains canonical, but short handles are easier for commands:

```bash
quantlab portfolio runs
quantlab risk simulate --run p-k9x2m
quantlab runs open p-k9x2m
quantlab runs open f-4zd8q --path-only
```

Lab-specific report commands are also available:

```bash
quantlab portfolio report --run p-k9x2m --open
quantlab factor report --run f-4zd8q --open
quantlab trading report --run t-3ab91 --open
quantlab alpha report --run a-m72qx --open
```

## Run Configuration And Parameters

This table summarizes user-configurable parameters exposed through CLI flags, YAML config files, environment variables, and code defaults.

| Parameter | Type | Required? | Default | Allowed values | How to set | Description |
|---|---:|---:|---:|---|---|---|
| `symbols` | string/list | Sometimes | `None` | Comma-separated tickers | CLI `--symbols`; YAML `symbols` for alpha | Explicit asset list. Required when no universe is provided for data, portfolio, and trading commands. |
| `universe` | string | Sometimes | `None` | YAML basename in `configs/universes/` | CLI `--universe`; alpha YAML `universe` | Loads symbols, benchmark, start date, asset classes, and max weights from a universe config. |
| `source` | enum | No | `yahoo` | `yahoo`, `alpaca` | CLI `--source`; universe YAML `source` | Market data source for ingestion/update. |
| `timeframe` | enum | No | `1d` | `1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d`, `1w` | CLI `--timeframe` | Bar interval for ingestion, update, and coverage. |
| `start` | date string | No | Varies | `YYYY-MM-DD` or ISO timestamp for intraday | CLI `--start`; YAML `date_range.start` | Start date for data fetches and backtests. |
| `end` | date string/null | No | `None` | `YYYY-MM-DD` | CLI `--end`; YAML `date_range.end` | End date; `None` generally means latest/today depending on workflow. |
| `layer` / `data_layer` | string | No | `bronze` | User-facing: `bronze`, `silver`; internal/advanced: `gold` | CLI `--layer`; alpha YAML `data_layer`; env `QUANTLAB_DATA_DIR` changes root | Data lake layer to read from or write to. Use `bronze` by default. |
| `skip_validation` | boolean | No | `false` | `true`, `false` | CLI `--skip-validation` | Skip data quality checks during ingest/update. |
| `all_universes` | boolean | No | `false` | `true`, `false` | CLI `data update --all-universes` | Refresh union of all configured universe symbols. |
| `since` | datetime/date string | No | `None` | ISO date/timestamp | CLI `data update --since` | Force a common refresh start for all update targets. |
| `sql` | string | Yes for `data query` | None | SQL accepted by DuckDB | Positional CLI argument | Query registered data lake views. |
| `limit` | integer | No | Command-specific | Positive integer | CLI `--limit`, `-n` | Maximum rows or runs to display. |
| `model` | enum | No | `equal_weight` | Portfolio model list above | CLI `portfolio backtest --model` | Allocation model used for a portfolio backtest. |
| `models` | CSV string | No | `equal_weight,inverse_vol,risk_parity,momentum` | Supported sweep model names | CLI `portfolio sweep --models` | Portfolio models to compare in a sweep. |
| `weights` | JSON object | Required for `fixed_weight` | `None` | JSON mapping symbol to float | CLI `--weights` | Fixed target weights for `fixed_weight`. |
| `factor_weights` | string/path/JSON/run id | No | `None` | JSON, path, or saved factor run id | CLI `--factor-weights` | Factor weights source for multifactor portfolios. |
| `factor_weighting` | enum | No | `top_k` | `top_k`, `top_quantile`, `softmax`, `score_weighted` | CLI `--factor-weighting` | Converts factor scores into portfolio weights. |
| `capital` | float | No | `100000.0` | Positive number | CLI `--capital`; alpha YAML `backtest.capital` | Initial capital for backtests. |
| `rebalance` | enum | No | `monthly` | `daily`, `weekly`, `monthly`, `quarterly`, `annual` | CLI `--rebalance`; alpha YAML `backtest.rebalance` | Portfolio/trading alpha rebalance cadence. |
| `rebalance_day` | enum | No | `first` | `first`, `last` | CLI `--rebalance-day`; alpha options registry | Period day used for scheduled portfolio rebalances. |
| `lookback` | integer | No | Varies | Positive integer | CLI `--lookback`; alpha YAML `backtest.lookback`; factor YAML `lookback` | Historical bars used by models/factors. |
| `lookbacks` | CSV integers | No | `63,126,252` | Positive integers | CLI `portfolio sweep --lookbacks` | Sweep candidate lookbacks. |
| `slippage` / `slippage_bps` | float | No | `5.0` | Basis points | CLI `--slippage`; alpha YAML `backtest.slippage_bps` | Simulated execution cost or slippage. |
| `fee_bps` | float | No | `5.0` | Basis points | CLI `trading run --fee-bps` | Active trading execution cost per turnover. |
| `execution_lag` | integer | No | `0` portfolio, `1` trading | Non-negative integer | CLI `--execution-lag`; alpha YAML `backtest.execution_lag` | Bars between signal generation and execution/fill. |
| `min_rebalance_drift` | float | No | `0.0` | Fraction | CLI `--min-rebalance-drift` | Skip scheduled rebalance unless a holding drifts by this amount. |
| `covariance_method` | enum | No | `shrinkage` | `sample`, `shrinkage`, `ewma` | CLI `--covariance-method` | Covariance estimator for optimization models. |
| `shrinkage` | float | No | `0.10` | Float | CLI `--shrinkage` | Diagonal shrinkage intensity. |
| `ewma_lambda` | float | No | `0.94` | Float | CLI `--ewma-lambda` | EWMA covariance decay lambda. |
| `robust_vol` | boolean | No | `false` | `true`, `false` | CLI `--robust-vol` | Use MAD-based volatility for inverse-volatility allocations. |
| `cash_return_mode` | enum | No | `zero` | `zero`, `risk_free`, `symbol` | CLI `--cash-return-mode` | Cash return assumption. |
| `cash_symbol` | string/null | No | `None` | Ticker | CLI `--cash-symbol` | Symbol used when `cash_return_mode=symbol`. |
| `allow_leverage` | boolean | No | `false` | `true`, `false` | CLI `--allow-leverage` | Allows target weights to exceed 1.0 gross exposure. |
| `max_gross_exposure` | float | No | `1.0` | Float | CLI `--max-gross-exposure` | Max absolute gross exposure after constraints. |
| `min_weight` | float | No | `0.0` | Fraction | CLI `--min-weight` | Minimum non-zero asset weight. |
| `max_weight` | float/null | No | `None`; may also come from universe | Fraction | CLI `--max-weight`; universe YAML `max_weight`; alpha YAML bucket/policy | Per-asset cap. |
| `max_turnover` | float/null | No | `None` | Fraction | CLI `--max-turnover`; alpha YAML `portfolio_policy.max_turnover` | One-way turnover cap per rebalance. |
| `min_cash` | float | No | `0.0` | Fraction | CLI `--min-cash`; alpha YAML `portfolio_policy.min_cash` | Minimum cash allocation. |
| `max_cash` | float | No | `1.0` | Fraction | CLI `--max-cash`; alpha YAML `portfolio_policy.max_cash` | Maximum cash allocation. |
| `asset_class_caps` | JSON/object | No | `{}` | Mapping asset class to cap | CLI `--asset-class-caps`; alpha YAML `portfolio_policy.asset_class_caps` / `bucket_policy.asset_class_caps` | Caps exposure by asset class. |
| `benchmark` | string/null | No | Universe benchmark or `SPY` | Ticker | CLI `--benchmark`; universe YAML `benchmark`; alpha YAML `benchmark` | Benchmark for metrics and relative factors. |
| `name` | string/null | No | Auto-generated or command-specific | Any string | CLI `--name`; alpha YAML `name` | Run or experiment display name. |
| `no_report` | boolean | No | `false` | `true`, `false` | CLI `--no-report`; factor YAML `no_report` | Skip HTML report generation. |
| `factor` | enum | No | `momentum` | `momentum`, `low_vol`, `trend` for `screen` | CLI `factor screen --factor` | Single factor used by quick screen. |
| `factors` | CSV/list | No | `momentum,low_vol,trend` | Registered factor names | CLI `--factors`; alpha YAML `factors`; factor YAML `factors` | Factors to evaluate. |
| `factor_grid` | object | No | `{}` | Per-factor parameter grids | Alpha YAML | Grid used by alpha factor workflows. |
| `horizons` | CSV/list integers | No | `21,63,126` | Positive integers | CLI `--horizons`; alpha/factor YAML `horizons` | Forward-return horizons. |
| `quantiles` | integer | No | `5` | Positive integer | CLI `--quantiles`; factor YAML | Number of factor buckets. |
| `winsorize_pct` | float | No | `0.01` | Tail fraction | CLI `--winsorize-pct`; YAML `preprocessing.winsorize_pct` | Cross-sectional winsorization. |
| `zscore_method` | enum | No | `standard` | `standard`, `rank` | CLI `--zscore-method`; YAML `preprocessing.zscore_method` | Factor standardization method. |
| `cost_bps` | float | No | `0.0` factor, `5.0` alpha bucket | Basis points | CLI `--cost-bps`; YAML `bucket_policy.cost_bps` | Turnover cost for factor or alpha metrics. |
| `objective` | string | No | `robust` | `robust` in current CLI help | CLI `--objective`; factor YAML | Factor optimization objective. |
| `walk_forward` | string/object | No | `756:252` factor; object in alpha | `train:test` or YAML object | CLI `--walk-forward`; alpha YAML `walk_forward` | Train/test windows for walk-forward validation. |
| `train_window` | integer | No | `756` | Positive integer | CLI sweep; alpha YAML `walk_forward.train_window` | Walk-forward training window. |
| `test_window` | integer | No | `252` | Positive integer | CLI sweep; alpha YAML `walk_forward.test_window` | Walk-forward test window. |
| `optimize` | boolean | No | `false` | `true`, `false` | CLI `factor run --optimize`; factor YAML `optimize` | Also optimize robust factor weights. |
| `template` | enum | No | `balanced_rotation` | `balanced_rotation`, `broad_softmax`, `concentrated_top_k`, `long_short_research` | CLI `alpha init/wizard --template` | Starter alpha config template. |
| `bucket_policy.method` | enum | No | `long_only_top_k` | `long_only_top_k`, `top_k`, `top_quantile`, `score_weighted`, `softmax`, `long_short_quantiles`, `sector_neutral_top_k` | Alpha YAML; CLI `alpha init --bucket-method` | Converts ranked scores into selected assets and weights. |
| `bucket_policy.top_k` | integer | No | `5` | Positive integer | Alpha YAML | Number of top assets for top-k policies. |
| `bucket_policy.top_quantile` | float | No | `0.30` | `(0, 1]` | Alpha YAML | Top fraction of universe to hold. |
| `bucket_policy.min_assets` | integer | No | `2` | Positive integer | Alpha YAML | Minimum number of selected assets. |
| `bucket_policy.turnover_cap` | float/null | No | `None` | Fraction | Alpha YAML | Turnover cap for alpha bucket policy. |
| `bucket_policy.tie_method` | enum | No | `symbol` | `symbol`, `score` | Alpha YAML | Tie-breaking method. |
| `portfolio_policy` | object | No | `{}` | Mapping | Alpha YAML | Additional portfolio constraints used by alpha workflow. |
| `approval_gates` | object | No | See schema | Mapping | Alpha YAML | Pass/fail thresholds used by alpha promotion. |
| `holdout_range` | object/null | No | `None` | `{start, end}` | Alpha YAML | Optional out-of-sample validation period. |
| `risk.enabled` | boolean | No | `false` | `true`, `false` | Alpha YAML | Enable risk simulation in alpha workflow. |
| `risk.method` / `method` | enum | No | `stationary_bootstrap` risk simulate; `permutation` montecarlo | Risk method lists above | CLI `--method`; alpha YAML `risk.method` | Simulation method. |
| `mode` | enum | No | `auto` | `auto`, `replay`, `returns` | CLI `risk simulate --mode` | Risk simulation mode. |
| `sims` | integer | No | `1000` risk; `250` alpha default | Positive integer | CLI `--sims`; alpha YAML `risk.sims` | Number of simulations. |
| `seed` | integer/null | No | `None` CLI; `42` alpha default | Integer | CLI `--seed`; alpha YAML `risk.seed` | Random seed. |
| `block_size` | integer | No | `20` | Positive integer | CLI `--block-size` | Bootstrap block size. |
| `sample_paths` | integer | No | `20` | Positive integer | CLI `--sample-paths` | Number of paths saved as a sample artifact. |
| `scenario` | enum | No | `gfc` | Stress scenario list above | CLI `risk stress --scenario` | Historical or synthetic stress scenario. |
| `shock_pct` | float | No | `-0.20` | Float | CLI `risk stress --shock` | Synthetic shock size. |
| `duration` | integer | No | `252` | Positive integer | CLI `risk regime --duration` | Regime simulation duration in days. |
| `strategy` | enum | No | `macd_rsi` | `macd_rsi`, `stat_arb`, `bollinger` | CLI `trading run --strategy` | Active trading strategy. |
| `shorts` | boolean | No | `false` | `true`, `false` | CLI `trading run --shorts` | Allow short selling where strategy supports it. |
| `price_col` | string | No | `adjusted_close` | Existing data column; falls back to `close` in some flows | CLI `--price-col`; code | Price column to use for backtests. |
| `query` / `filter` | string/null | No | `None` | Comma-separated terms | CLI `--filter`, `-f` | Filter saved run tables. |
| `sort_by` | enum/string | No | `date` | Command-specific sort keys | CLI `--sort` | Sort saved runs or comparisons. |
| `ascending` | boolean | No | `false` | `true`, `false` | CLI `--asc` | Sort ascending instead of descending. |
| `open_report` | boolean | No | `false` | `true`, `false` | CLI `--open` | Open an HTML report in a browser. |
| `yes` | boolean | No | `false` | `true`, `false` | CLI `runs --yes` | Apply destructive/moving run-management actions instead of dry run. |
| `keep` | integer | No | `20` | Non-negative integer | CLI `runs prune --keep` | Number of newest runs to keep per lab. |
| `lab` | enum | No | `all` | `all`, `portfolio`, `trading`, `factor` | CLI `runs prune --lab` | Run namespace to prune. |
| `ALPACA_API_KEY` | string | Required for Alpaca | `""` | Alpaca key | Environment or `.env` | Alpaca API key. |
| `ALPACA_SECRET_KEY` | string | Required for Alpaca | `""` | Alpaca secret | Environment or `.env` | Alpaca API secret. |
| `ALPACA_FEED` | enum | No | `iex` | `iex`, `sip` | Environment or `.env` | Alpaca market data feed. |
| `QUANTLAB_DATA_DIR` | path | No | `./data` | Path | Environment or `.env` | Root data lake directory. |
| `QUANTLAB_RUNS_DIR` | path | No | `./runs` | Path | Environment or `.env` | Root saved runs directory. |
| `QUANTLAB_LOG_LEVEL` | string | No | `INFO` | Logging level string | Environment or `.env` | Stored in settings for non-CLI/library use. The CLI currently uses `--verbose` as the primary logging control. |

Recommended settings:

- First data workflow: `--source yahoo --timeframe 1d --layer bronze`.
- Daily research with derived returns and SMAs: `quantlab data ingest --universe core_etfs --layer silver`.
- Portfolio baseline: `--model equal_weight --rebalance monthly`.
- Portfolio risk-aware baseline: `--model risk_parity --lookback 120 --covariance-method shrinkage`.
- Factor baseline: `--factors momentum,low_vol,trend --horizons 21,63,126 --quantiles 5`.
- Alpha first run: start from `quantlab alpha wizard`, validate, then run `alpha data-check` before `alpha run`.
- Risk default: `risk simulate --method stationary_bootstrap --mode auto --sims 1000`.

## Configuration Files And Environment Variables

Supported config files:

- `.env`: loaded by `pydantic-settings` from the current working directory.
- `configs/universes/*.yaml`: universe definitions.
- `configs/alpha/*.yaml`: alpha experiment configs.
- Factor YAML configs for `quantlab factor run --config`: research and optimization settings for the unified factor workflow.
- `pyproject.toml`: packaging, dependencies, console script, Ruff, mypy, and pytest settings.

### Environment Variables

Example `.env`:

```dotenv
ALPACA_API_KEY=xxxxxx
ALPACA_SECRET_KEY=xxxxxx
ALPACA_FEED=iex

QUANTLAB_DATA_DIR=./data
QUANTLAB_RUNS_DIR=./runs
QUANTLAB_LOG_LEVEL=INFO
```

Settings are loaded by `SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")`. Environment variables and `.env` values map directly to fields in `src/quantlab/settings.py`.

Precedence:

- For `Settings`, real environment variables should be treated as higher priority than `.env`, followed by class defaults.
- For CLI workflows, explicit CLI options control the current run.
- For `quantlab factor run`, the code loads YAML first and then uses explicitly provided CLI values when they are not `None`; defaults come from code when neither CLI nor YAML provides a value.
- For `quantlab alpha run`, configuration comes from the YAML file, with only `--no-report` available as a run-time CLI override.
- For logging, prefer the CLI-level `--verbose` flag when running commands. `QUANTLAB_LOG_LEVEL` remains available in settings, but it is not the main CLI logging switch in the current implementation.

### Universe YAML Example

Universe files live in `configs/universes/` and are loaded by basename:

```yaml
name: core_etfs
description: Core ETF universe covering broad equity, bonds, gold, and cash proxy
symbols:
  - SPY
  - QQQ
  - BND
  - SGOV
  - GLD
benchmark: SPY
start_date: "2010-01-01"
source: yahoo
asset_classes:
  SPY: us_equity_broad
  QQQ: us_equity_growth
  BND: us_bond_aggregate
  SGOV: us_treasury_short
  GLD: commodity_gold
max_weight:
  SPY: 0.70
  QQQ: 0.50
  BND: 0.60
  SGOV: 0.40
  GLD: 0.25
```

Available universes in the repository:

- `core_etfs`
- `defensive_basket`
- `dji_constituents`
- `equal_weight_index_proxies`
- `qqq_growth_core`
- `quality_dividend_proxies`
- `sector_etfs`
- `size_factor_proxies`
- `sp500_large_cap_core`

### Alpha YAML Example

```yaml
name: sector_rotation_v1
hypothesis: Sector ETFs with strong momentum, lower realized volatility, and positive trend should outperform.
universe: sector_etfs
benchmark: SPY
data_layer: bronze

date_range:
  start: "2012-01-01"
  end: "2024-12-31"

holdout_range:
  start: "2022-01-01"
  end: "2024-12-31"

factors:
  - momentum
  - low_vol
  - trend

factor_grid:
  momentum:
    lookback: [63, 126, 252]
  low_vol:
    lookback: [21, 63, 126]
  trend:
    fast: [20, 50]
    slow: [100, 200]

preprocessing:
  winsorize_pct: 0.01
  zscore_method: standard

horizons: [21, 63, 126]

bucket_policy:
  method: softmax
  top_k: 3
  min_assets: 3
  max_weight: 0.40
  cost_bps: 5.0
  rebalance_frequency: monthly

portfolio_policy:
  max_turnover: 0.35
  min_cash: 0.00
  max_cash: 0.15
  asset_class_caps:
    us_equity_sector: 1.0

backtest:
  capital: 100000
  rebalance: monthly
  lookback: 120
  slippage_bps: 5.0
  execution_lag: 1

walk_forward:
  train_window: 756
  test_window: 252

risk:
  enabled: true
  method: stationary_bootstrap
  sims: 500
  seed: 42

approval_gates:
  min_sharpe: 0.75
  min_sortino: 1.00
  min_excess_cagr_pct: 0.0
  max_drawdown_pct: -20.0
  max_turnover_pct: 250.0
  max_cost_pct: 5.0
  require_holdout: true
```

Generate a JSON Schema for editor support:

```bash
quantlab alpha schema --output docs/alpha_config.schema.json
```

### Factor Run YAML Schema And Example

`quantlab factor run --config` accepts a YAML mapping. The mapping can either be at the top level or nested under a `factor:` key. CLI options override YAML values when the corresponding CLI option is explicitly provided.

Current accepted fields:

| Field | Type | Required? | Default | Allowed values | Description |
|---|---:|---:|---:|---|---|
| `universe` | string | Yes unless CLI `--universe` is passed | None | Universe config name | Universe to research. |
| `factors` | list/string | No | `["momentum", "low_vol", "trend"]` | Registered factor names | Factors to evaluate. |
| `horizons` | list/string | No | `[21, 63, 126]` | Positive integers | Forward-return horizons in days. |
| `lookback` | integer | No | `252` | Positive integer | Default factor lookback in bars. |
| `quantiles` | integer | No | `5` | Positive integer | Number of factor score buckets. |
| `preprocessing.winsorize_pct` or `winsorize_pct` | float | No | `0.01` | Tail fraction | Cross-sectional winsorization tail fraction. |
| `preprocessing.zscore_method` or `zscore_method` | string | No | `standard` | `standard`, `rank` | Factor score normalization method. |
| `cost_bps` | float | No | `0.0` | Basis points | Turnover cost for net spread metrics. |
| `optimize` | boolean | No | `false` | `true`, `false` | Also run robust factor weight optimization. |
| `objective` | string | No | `robust` | `robust` | Optimization objective currently exposed by the CLI. |
| `walk_forward` | string | No | `756:252` | `train:test` bars | Train/test windows for factor optimization. |
| `layer` | string | No | `bronze` | `bronze`, `silver` | Data lake layer to read from. |
| `no_report` | boolean | No | `false` | `true`, `false` | Skip HTML report and notebook generation when true. |
| `report` | boolean | No | `true` | `true`, `false` | Alternative way to disable report generation with `report: false`. |

Example:

```yaml
factor:
  universe: sector_etfs
  factors:
    - momentum
    - low_vol
    - trend
  horizons: [21, 63, 126]
  lookback: 252
  quantiles: 5

  preprocessing:
    winsorize_pct: 0.01
    zscore_method: standard

  cost_bps: 5.0
  optimize: true
  objective: robust
  walk_forward: "756:252"
  layer: bronze
  report: true
```

Run it:

```bash
quantlab factor run --config configs/factor/sector_rotation.yaml
```

## Input And Output Formats

### Inputs

- Symbol lists: comma-separated ticker strings such as `SPY,QQQ,BND`.
- Universe configs: YAML files in `configs/universes/`.
- Alpha experiment configs: YAML files, usually in `configs/alpha/`.
- Factor run configs: YAML mappings accepted by `factor run --config`; see the factor schema above.
- Stored market data: partitioned Parquet files in the data lake.
- SQL queries: DuckDB SQL strings passed to `quantlab data query`.
- Saved run IDs or run directories: accepted by report, inspect, constituents, and risk commands.

### Data Lake Output

`DataStore.write_bars()` writes Parquet files partitioned by source, symbol, and year:

```text
data/<layer>/<dataset>/source=<source>/symbol=<symbol>/year=<year>/data.parquet
```

Examples:

```text
data/bronze/bars/source=yahoo/symbol=SPY/year=2024/data.parquet
data/silver/bars/source=yahoo/symbol=SPY/year=2024/data.parquet
```

DuckDB views registered by `DataQuery` when matching Parquet files exist:

- `bronze_bars`
- `silver_bars`
- `silver_returns`
- `silver_prices`
- `gold_features`
- `gold_signals`

Canonical bar columns include:

```text
symbol, timestamp, timeframe, source, feed, open, high, low, close,
adjusted_close, volume, vwap, trade_count, currency, timezone
```

### Data Lake Layers

Use `bronze` unless you have a specific reason to do otherwise.

| Layer | Practical use | Notes |
|---|---|---|
| `bronze` | Default user-facing layer for ingested OHLCV bars. | Stores canonical vendor bars partitioned by source, symbol, and year. Most backtests and research commands default here. |
| `silver` | Daily research layer with derived fields. | When ingesting daily bars to `silver`, the CLI computes returns and simple moving averages before writing. Use this when a workflow needs cleaner or enriched daily data. |
| `gold` | Advanced/internal derived outputs. | The query layer has views for gold features and signals if files exist, but most current CLI workflows do not require users to write to gold directly. |

If you are unsure, ingest to `bronze` first. Use `silver` for daily research experiments that benefit from precomputed returns and SMAs. Treat `gold` as an advanced output layer for features/signals rather than the normal starting point.

### Run Artifacts

Saved runs live under `QUANTLAB_RUNS_DIR`, default `./runs`:

```text
runs/portfolio/
runs/trading/
runs/factor/
runs/alpha/
```

Common artifacts include Parquet files for equity curves, returns, weights, trades, diagnostics, JSON summaries or approval files, HTML reports, notebooks for factor workflows, and NumPy arrays for legacy Monte Carlo paths.

Exact artifact names vary by lab and command; use the CLI output after each run for the authoritative paths.

## Project Structure

```text
quant-lab/
|-- configs/
|   |-- alpha/              # Example alpha experiment YAML files
|   `-- universes/          # Universe YAML definitions
|-- data/                   # Local Parquet data lake, configurable by QUANTLAB_DATA_DIR
|-- docs/                   # Workflow and report reference docs
|-- runs/                   # Saved run artifacts, configurable by QUANTLAB_RUNS_DIR
|-- templates/              # Copyable boilerplates for custom research extensions
|-- src/quantlab/
|   |-- cli/                # Typer CLI entry point and command groups
|   |-- qdata/              # Data schemas, sources, storage, transforms, validation
|   |-- indicators/         # Polars indicator helpers
|   |-- portfolio_lab/      # Portfolio models, backtester, reporting, run management
|   |-- factor_lab/         # Factor registry, research, optimization, reports
|   |-- alpha_lab/          # Alpha YAML schemas, wizard, workflow, run management
|   |-- risk_lab/           # Risk engine, Monte Carlo, scenarios, reports
|   |-- trading_lab/        # Active trading backtester and strategies
|   |-- reports/            # Shared reporting utilities
|   `-- settings.py         # Environment-backed application settings
|-- tests/                  # pytest suite
|-- pyproject.toml          # Package metadata, dependencies, tool config
|-- README.md               # Existing README
`-- TUTORIAL.md             # Developer strategy tutorial
```

## Developer Guide

### Run Locally

```bash
conda create -n quantlab python=3.12
conda activate quantlab
python -m pip install -e ".[dev]"
quantlab --help
```

With `uv`:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
quantlab --help
```

When running directly from source without installing:

```bash
PYTHONPATH=src python -m quantlab.cli.main --help
```

### Tests

```bash
pytest
pytest tests/test_qdata/ -v
pytest tests/test_cli/ -v
pytest tests/test_portfolio_lab/ -v
```

The repository configures pytest in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-v --tb=short"
```

### Formatting, Linting, And Types

Configured tools:

```bash
ruff check .
mypy src
```

Ruff is configured for line length `100`, Python target `py312`, and lint rules `E`, `F`, `I`, `N`, `UP`, `ANN` with `ANN101` and `ANN102` ignored.

### Add A New CLI Command

1. Add a Typer command to the appropriate module in `src/quantlab/cli/`.
2. If it is a new command group, create a new `*_commands.py` module and register it in `src/quantlab/cli/main.py` with `app.add_typer(...)`.
3. Keep option names, defaults, and allowed values explicit in the Typer function signature.
4. Add tests under `tests/test_cli/`.
5. Update this README and any workflow guide in `docs/`.

### Extension Templates

Copyable boilerplates live in `templates/`. They are intentionally outside `src/quantlab/` so they do not become live code until you copy and register them.

| Template | Purpose |
|---|---|
| `templates/python/portfolio_model_template.py` | Custom allocation model skeleton. |
| `templates/python/trading_strategy_template.py` | Custom active trading strategy skeleton. |
| `templates/python/factor_template.py` | Custom factor registry and raw-factor calculation skeleton. |
| `templates/python/indicator_template.py` | Custom Polars indicator skeleton. |
| `templates/python/risk_method_template.py` | Custom risk simulation method skeleton. |
| `templates/python/stress_scenario_template.py` | Custom historical stress scenario skeleton. |
| `templates/python/data_source_template.py` | Custom market data source skeleton. |
| `templates/configs/universe_template.yaml` | Custom universe YAML. |
| `templates/configs/alpha_experiment_template.yaml` | Alpha experiment YAML. |
| `templates/configs/factor_run_template.yaml` | Factor run YAML. |

Start with [templates/README.md](/Users/lamderek/Developer/quant-lab/templates/README.md) for copy targets and registration points.

### Add A Portfolio Allocation Model

Portfolio models live in `src/quantlab/portfolio_lab/models/`. Existing models implement the allocation model interface and are wired into `portfolio backtest` in `src/quantlab/cli/portfolio_commands.py`.

To add a model:

1. Implement the model in `portfolio_lab/models/`.
2. Export it from `portfolio_lab/models/__init__.py` if needed.
3. Add it to the `model_map` or relevant sweep factory in `portfolio_commands.py`.
4. Add tests for allocation behavior and CLI invocation.

### Add A Factor

User-facing factor discovery is driven by `src/quantlab/factor_lab/registry.py`, and factor calculations are implemented in the factor lab modules.

To add a factor:

1. Implement the factor calculation in the factor lab.
2. Add a `FactorDefinition` to `FACTOR_REGISTRY` with its name, description, default spec, direction, benchmark requirement, and example grid.
3. Confirm the factor works with `quantlab alpha options factors` and `quantlab factor research --factors <new_factor>`.
4. Add tests for factor calculation, registry discovery, and any CLI workflow that should expose it.

### Add A Trading Strategy

Trading strategies live in `src/quantlab/trading_lab/strategies/`. Existing CLI choices are wired in `src/quantlab/cli/trading_commands.py`.

To add a strategy:

1. Implement a strategy class that returns signal and indicator DataFrames.
2. Export it from `trading_lab/strategies/__init__.py`.
3. Add it to the `trading run` strategy selection logic and `KNOWN_STRATEGIES`.
4. Add tests and update CLI docs.

### Design Choices

- CLI-first workflow using Typer and Rich.
- Local-first storage using partitioned Parquet files rather than a database server.
- DuckDB views provide SQL access over Parquet files.
- Polars is used for data transformations and price matrices.
- Run artifacts are saved to lab-specific namespaces under `runs/`.
- Configured universes keep symbol lists, benchmarks, asset classes, and constraints versionable.
- Alpha experiments use typed Pydantic YAML schemas and validation before long-running jobs.

## Troubleshooting

| Error or symptom | Likely cause | Suggested fix |
|---|---|---|
| `quantlab: command not found` | Package is not installed in the active environment. | Activate the virtual environment and run `pip install -e ".[dev]"`. |
| `ModuleNotFoundError: No module named 'quantlab'` | Running from source without installing or setting `PYTHONPATH`. | Install editable package or run with `PYTHONPATH=src`. |
| `Alpaca API credentials not found` | `ALPACA_API_KEY` or `ALPACA_SECRET_KEY` is missing. | Copy `.env.example` to `.env` and set credentials, or export env vars. |
| `No data found in bronze/bars` | Data was not ingested for the requested symbols/layer. | Run `quantlab data ingest --universe <name> --source yahoo --layer bronze`. |
| `Missing ingested data for ...` | Some requested symbols are absent in the data lake. | Ingest the missing tickers or use a universe with available symbols. |
| `Not enough data. Have X bars, need Y.` | Lookback is longer than available aligned history. | Ingest more history or reduce `--lookback`. |
| `--weights JSON required for fixed_weight model` | `portfolio backtest --model fixed_weight` needs explicit weights. | Pass `--weights '{"SPY":0.6,"BND":0.4}'`. |
| `Invalid --asset-class-caps JSON` | JSON string is malformed. | Use valid JSON, for example `--asset-class-caps '{"us_equity_sector":0.6}'`. |
| `Portfolio run not found` | Risk/report command cannot resolve the run ID/path. | Run `quantlab portfolio runs` and use a current run ID or full directory. |
| `Report missing for ... run` | The original run skipped report generation or report generation failed. | Re-run without `--no-report` or use the lab-specific report command where supported. |
| `Alpha config failed schema validation` | YAML field is missing, misspelled, or has invalid type/value. | Run `quantlab alpha validate --config <path>` and `quantlab alpha options`. |
| `Cannot promote: approval gates failed` | Alpha run did not pass its configured gates. | Inspect `approval.json`, adjust the experiment, or rerun with different settings. |
| Yahoo intraday returns no data | Yahoo intraday has limited lookback and availability. | Use a shorter date range or use Alpaca for intraday data. |

## Limitations And Future Work

Known limitations from the current code and docs:

- Yahoo intraday data is explicitly documented in code as limited to roughly 60 days and potentially unreliable.
- Alpaca ingestion requires API credentials and only supports mapped timeframes in the Alpaca source.
- Some allowed values are enforced manually rather than by Typer `Choice`/Enum annotations, so invalid values may fail at runtime instead of in CLI parsing.
- `risk_parity_voltarget` is supported in code, but the current CLI help text does not list it in the portfolio model help string.
- `risk montecarlo` is a legacy-style command with a different method list from `risk simulate`.
- Report generation can fail independently from a successful backtest or simulation.
- The exact schema for artifacts in each run folder is not documented centrally yet.

Possible future improvements:

- Add Typer enum/choice annotations for all constrained string options.
- Promote the documented factor config mapping into a dedicated Pydantic schema and sample file.
- Wire `QUANTLAB_LOG_LEVEL` into CLI logging if environment-driven CLI logging becomes desirable.
- Generate CLI reference documentation automatically from Typer.
- Add a central artifact manifest per lab.
- Add more examples for custom universes, custom factors, and strategy plugins.
- Document data vendor limitations and rate limits in more detail.

## Documentation Positioning

This README should be the main front door for both users and developers: install it, run common workflows, understand configuration, and learn where to edit Python for custom research. The deeper workflow files in `docs/` can stay as focused walkthroughs for data, portfolio, factor, alpha, and risk work.
