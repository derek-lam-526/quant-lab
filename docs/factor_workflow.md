# Factor Research Workflow Guide

This guide covers a practical factor research loop with `quantlab factor`:

1. Prepare a research universe with enough history.
2. Screen single factors and the default composite.
3. Run a full factor research pass.
4. Optimize factor weights with walk-forward validation.
5. Inspect saved constituents and reports.
6. Feed the winning factor weights into a portfolio backtest.

## 1. Prepare The Universe

Make sure the universe and benchmark are already in the local data lake:

```bash
quantlab data ingest --universe sector_etfs --source yahoo --start 2010-01-01
quantlab data coverage --universe sector_etfs
```

The factor workflow will load the benchmark too when it is part of the universe config.

## 2. Run A Quick Single-Factor Screen

Use `screen` when you want a snapshot of the current cross-section:

```bash
quantlab factor screen --universe sector_etfs --factor momentum --lookback 252 --top-k 5
```

Other common screens:

```bash
quantlab factor screen --universe sector_etfs --factor low_vol --lookback 63 --top-k 5
quantlab factor screen --universe sector_etfs --factor trend --lookback 200 --top-k 5
```

This is a good first pass for seeing which assets are already clustering at the top or bottom of a factor.

## 3. Check The Default Composite

If you want a quick multifactor rank without running the full tear sheet:

```bash
quantlab factor composite --universe sector_etfs --top-k 10
```

The built-in composite uses:

- 50% momentum
- 30% low volatility
- 20% trend

## 4. Run A Full Factor Research Pass

Use `research` when you want factor metrics, reports, and saved run artifacts:

```bash
quantlab factor research \
  --universe sector_etfs \
  --factors momentum,low_vol,trend \
  --horizons 21,63,126 \
  --lookback 252 \
  --quantiles 5 \
  --winsorize-pct 0.01 \
  --zscore-method standard \
  --cost-bps 5
```

This saves a factor run under `runs/factor/` with:

- Score panels
- Raw factor panels
- Forward return panels
- Evaluation summaries
- Constituents
- Alphalens-style factor data
- An HTML report
- A notebook for drilldown

## 5. Run The Unified Factor Workflow

If you want one command that can also optimize weights, use `run`:

```bash
quantlab factor run \
  --universe sector_etfs \
  --factors momentum,low_vol,trend \
  --horizons 21,63,126 \
  --lookback 252 \
  --quantiles 5 \
  --cost-bps 5 \
  --optimize \
  --walk-forward 756:252
```

This is the best default entry point when you are moving from raw factor research toward portfolio construction.

## 6. Optimize Factor Weights Explicitly

If you already know the factor set and want to focus on robust weighting:

```bash
quantlab factor optimize \
  --universe sector_etfs \
  --factors momentum,low_vol,trend \
  --horizons 21,63,126 \
  --walk-forward 756:252 \
  --cost-bps 5
```

This writes a `factor_weights.json` artifact inside the factor run directory.

That artifact is especially useful because `quantlab portfolio backtest --model multifactor` can consume it later.

## 7. Use A YAML Config For Repeatable Runs

When you are iterating seriously, a config file is easier to version and rerun.

Example `configs/factor/sector_rotation.yaml`:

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
  cost_bps: 5
  optimize: true
  walk_forward: "756:252"
  preprocessing:
    winsorize_pct: 0.01
    zscore_method: standard
```

Run it with:

```bash
quantlab factor run --config configs/factor/sector_rotation.yaml
```

## 8. Inspect Saved Factor Runs

List prior runs:

```bash
quantlab factor runs
```

Filter if needed:

```bash
quantlab factor runs --filter sector_etfs,momentum
```

If you already know the run id, reopen the report:

```bash
quantlab factor report --run 2026-05-07T14-30-12_sector_etfs_factor_research
```

## 9. Inspect The Actual Constituents

Once a factor run is saved, inspect the ranked members behind the metrics:

```bash
quantlab factor constituents --run 2026-05-07T14-30-12_sector_etfs_factor_research --factor momentum --date latest --quantile top
```

Useful variations:

```bash
quantlab factor constituents --run <run-id> --factor low_vol --quantile bottom
quantlab factor constituents --run <run-id> --date 2024-12-31 --quantile all --limit 50
```

This is where you check whether the factor is selecting the kind of assets you expected.

## 10. Move From Factor Research Into Portfolio Construction

Use the optimized weight artifact directly in a multifactor portfolio backtest:

```bash
quantlab portfolio backtest \
  --universe sector_etfs \
  --model multifactor \
  --factor-weights runs/factor/<factor-run-id>/factor_weights.json \
  --factor-weighting top_k \
  --lookback 252 \
  --rebalance monthly
```

If you only have the factor run id, you can pass that instead of the full file path:

```bash
quantlab portfolio backtest \
  --universe sector_etfs \
  --model multifactor \
  --factor-weights <factor-run-id>
```

## 11. A Practical Research Loop

This is a solid day-to-day workflow:

```bash
quantlab data ingest --universe sector_etfs --source yahoo --start 2010-01-01
quantlab factor screen --universe sector_etfs --factor momentum --lookback 252 --top-k 5
quantlab factor composite --universe sector_etfs --top-k 10
quantlab factor run --universe sector_etfs --factors momentum,low_vol,trend --horizons 21,63,126 --cost-bps 5 --optimize --walk-forward 756:252
quantlab factor runs
quantlab factor constituents --run <factor-run-id> --factor momentum --quantile top
```

## 12. Practical Notes

- `screen` is for fast current-state inspection.
- `research` is for a single full tear sheet.
- `run` is the best all-around workflow command.
- `optimize` is the right tool when factor selection is stable and weighting is the main question.
- Always inspect the constituent tables before trusting a strong IC or spread Sharpe number.
