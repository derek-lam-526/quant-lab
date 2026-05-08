# Alpha Workflow Guide

This guide walks through a typical end-to-end alpha research loop using `quantlab alpha`.

The workflow is CLI-first:

1. Create a starter config.
2. Adjust the factor grid, holdout window, and approval gates.
3. Confirm the universe has enough local data.
4. Run the full alpha experiment.
5. Review saved artifacts and compare runs.
6. Promote a run only after the gates pass.

## 1. Create A Starter Config

The friendliest path is the guided wizard:

```bash
quantlab alpha wizard --output configs/alpha/sector_rotation.yaml
```

The wizard shows numbered tables for universes, templates, factors, bucket methods, and
risk methods. Factor selection supports multiple choices:

```text
Choose factors [momentum,low_vol,trend]: 1,2,4
```

Single-method settings, such as bucket method or risk method, accept exactly one number or
name. If you enter multiple values there, the wizard asks again instead of writing an
ambiguous config.

You can also start the same guided flow from `init`:

```bash
quantlab alpha init --interactive --universe sector_etfs --output configs/alpha/sector_rotation.yaml
```

For scripts and repeatable setup, keep using the noninteractive form:

```bash
quantlab alpha init --universe sector_etfs --output configs/alpha/sector_rotation.yaml
```

This writes a YAML config with:

- A research hypothesis
- A universe and benchmark
- A factor grid for momentum, low volatility, and trend
- A holdout range
- Default approval gates

Use templates when you want better defaults without walking through every prompt:

```bash
quantlab alpha init --universe core_etfs --template broad_softmax --output configs/alpha/core_softmax.yaml
quantlab alpha wizard --template long_short_research --output configs/alpha/long_short.yaml
```

## 2. Edit The Experiment Config

Open `configs/alpha/sector_rotation.yaml` and tune it for the research idea.

You do not need to memorize config strings. Ask QuantLab for valid options:

```bash
quantlab alpha options
quantlab alpha options bucket-policy
quantlab alpha options factors
quantlab alpha options risk
```

Use machine-readable output when you want snippets or editor tooling:

```bash
quantlab alpha options risk --format yaml
quantlab alpha options bucket-policy --format json
```

Before running a long experiment, validate the YAML and get typo suggestions:

```bash
quantlab alpha validate --config configs/alpha/sector_rotation.yaml
```

For editor autocomplete, generate the schema:

```bash
quantlab alpha schema --output docs/alpha_config.schema.json
```

Example:

```yaml
name: sector_rotation_v1
hypothesis: Sector ETFs with strong medium-term momentum, lower realized volatility, and positive trend should outperform over 1-3 month horizons.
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
  method: long_only_top_k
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
  max_average_turnover_pct: 75.0
  max_cost_pct: 5.0
  require_holdout: true
```

## 3. Ingest Or Refresh Data

The alpha workflow reads from the local Parquet lake, so make sure the universe is loaded first:

```bash
quantlab data ingest --universe sector_etfs --source yahoo --start 2012-01-01
quantlab data coverage --universe sector_etfs
```

If the benchmark is not part of the tradable universe, ingest it too:

```bash
quantlab data ingest --symbols SPY --source yahoo --start 2012-01-01
```

## 4. Run A Data Readiness Check

Before spending time on research, validate local coverage:

```bash
quantlab alpha data-check --config configs/alpha/sector_rotation.yaml
```

Look for:

- Missing symbols
- Thin history
- Weak adjusted-close coverage
- Poor overlap versus the benchmark
- Duplicate bar warnings

If the check fails, fix the data first and rerun it.

## 5. Run The Full Alpha Experiment

Execute the full workflow:

```bash
quantlab alpha run --config configs/alpha/sector_rotation.yaml
```

This runs:

- Data-readiness diagnostics
- Factor candidate expansion from the grid
- Training-period factor research
- Robust factor-weight optimization
- Composite combination scoring
- Bucket generation
- Portfolio backtest
- Holdout validation
- Risk simulation if enabled
- Approval gate evaluation
- Run artifact persistence

The command prints a starting summary immediately, then keeps a spinner and elapsed timer
updated through the slow stages such as factor research, optimization, portfolio backtest,
forward validation, and risk simulation.

If you want the artifacts without generating the top-level HTML report:

```bash
quantlab alpha run --config configs/alpha/sector_rotation.yaml --no-report
```

Performance note: many numeric operations already run inside Polars, NumPy, SciPy, or
CVXPY, which may use native threads internally. Add Python-level parallelism only after
profiling a slow run. The most promising future speedup is parallelizing independent
factor-grid evaluations or simulation batches with separate workers, not adding threads
around every stage.

## 6. Inspect The Saved Artifacts

Each run is saved under `runs/alpha/<timestamp>_<name>/`.

Useful artifacts include:

- `metadata.json`: resolved config and linked child artifacts
- `data_quality.parquet`: symbol-level readiness diagnostics
- `factor_lineage.json`: expanded factor specs and required history
- `leaderboard.parquet`: factor leaderboard
- `combination_leaderboard.parquet`: equal-weight, optimized, and single-factor composite results
- `factor_weights.json`: optimized factor weights and optimization diagnostics
- `factor_weights.parquet`: factor weights with robust score components and lineage
- `factor_scores.parquet`: per-date, per-symbol, per-factor scores
- `composite_scores.parquet`: optimized composite scores and ranks by date
- `rebalance_buckets.parquet`: bucket decisions for each rebalance signal date
- `latest_bucket.parquet`: latest ranked constituent bucket
- `forward_validation.json`: train versus holdout validation summary
- `approval.json`: pass/fail decision for gates
- `summary.parquet`: headline strategy and risk metrics
- `report.html`: experiment dossier, when report generation is enabled

You can also open the linked child runs:

- The factor research run under `runs/factor/`
- The portfolio backtest run under `runs/portfolio/`
- The risk simulation output under the portfolio run's `risk/` folder when enabled

## 7. Investigate A Run

Use `inspect` when you want to refine the strategy instead of only reading headline performance.

Show the optimized factor mix:

```bash
quantlab alpha inspect --run <run-id> --view weights
```

Inspect the latest composite asset scores and ranks:

```bash
quantlab alpha inspect --run <run-id> --view scores --date latest
```

Inspect one raw factor score panel:

```bash
quantlab alpha inspect --run <run-id> --view scores --factor momentum_lb63 --date latest
```

Inspect the latest selected bucket and target weights:

```bash
quantlab alpha inspect --run <run-id> --view bucket --date latest --selected-only
```

Inspect the scores and weights as of a specific date:

```bash
quantlab alpha inspect --run <run-id> --view scores --date 2022-06-11
quantlab alpha inspect --run <run-id> --view bucket --date 2022-06-11 --selected-only
```

By default, `--date` uses as-of behavior. If the requested date is not a saved trading
or rebalance date, QuantLab uses the latest available saved timestamp on or before that
date and prints which date was used. Use `--date-mode exact` when you want an exact match
only, or `--date-mode nearest` when the closest saved date on either side is acceptable.

You can also filter by symbol:

```bash
quantlab alpha inspect --run <run-id> --view bucket --symbol SPY
```

## 8. Compare Multiple Alpha Runs

Once you have a few experiments, compare them:

```bash
quantlab alpha compare
```

This gives a quick ranking view across:

- Universe
- Bucket method
- Portfolio weighting mode
- Sharpe
- CAGR
- Max drawdown
- Holdout Sharpe
- Gate status

Use filters once the run directory gets busy:

```bash
quantlab alpha compare --filter sector,softmax --sort sharpe
quantlab alpha compare --universe core_etfs --method softmax --passed
quantlab alpha compare --approved --with-report
```

Sort options include `date`, `sharpe`, `cagr`, `drawdown`, `holdout`, `method`, and `universe`.

## 9. Promote A Passing Run

Only promote a run after its approval gates pass:

```bash
quantlab alpha promote --run 2026-05-07T14-30-12_sector_rotation_v1
```

Promotion updates `approval.json` with:

- `status: approved`
- `approved_at`

If any gates fail, promotion is blocked and the CLI prints the failing checks.

Turnover gates use two different lenses:

- `max_turnover_pct` caps total turnover across the whole backtest.
- `max_average_turnover_pct` caps the average turnover per executed rebalance.

For long backtests, total turnover can naturally become large even when each rebalance is
reasonable. Use the average turnover gate to judge whether the strategy is too aggressive
at each rebalance, and use the total turnover gate when you specifically care about full
period trading volume.

## 10. A Practical Research Loop

One simple repeatable loop looks like this:

```bash
quantlab alpha init --universe sector_etfs --output configs/alpha/sector_rotation.yaml
quantlab data ingest --universe sector_etfs --source yahoo --start 2012-01-01
quantlab data ingest --symbols SPY --source yahoo --start 2012-01-01
quantlab alpha data-check --config configs/alpha/sector_rotation.yaml
quantlab alpha run --config configs/alpha/sector_rotation.yaml
quantlab alpha compare
```

Then iterate by changing one thing at a time:

- Add or remove factors
- Tighten the factor grid
- Change the bucket policy
- Adjust turnover or drawdown gates
- Move the holdout window
- Increase slippage or execution lag assumptions

## 11. Notes For Good Hygiene

- Keep the holdout period untouched while you tune the training setup.
- Treat `alpha data-check` as mandatory before any serious run.
- Use smaller grids first, then widen them once the workflow behaves well.
- Compare multiple runs instead of trusting a single attractive backtest.
- Prefer promotion only when both portfolio and risk gates make sense for the strategy class.
