# Portfolio Construction And Backtesting Workflow Guide

This guide covers the typical QuantLab portfolio loop:

1. Prepare the investable universe.
2. Run a first backtest with a simple model.
3. Add constraints and policy controls.
4. Reuse factor weights for multifactor portfolios.
5. Sweep models and parameters out of sample.
6. Review saved runs, reports, and constituent history.

## 1. Prepare The Universe

Backtests need a universe, a benchmark, and enough local price history:

```bash
quantlab data ingest --universe core_etfs --source yahoo --start 2010-01-01
quantlab data coverage --universe core_etfs
```

If you plan to use a symbol-based cash return mode, ingest the cash symbol too:

```bash
quantlab data ingest --symbols SGOV --source yahoo --start 2010-01-01
```

## 2. Run A Simple Baseline Backtest

Start with `equal_weight` to get a benchmark for the rest of your model work:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model equal_weight \
  --start 2015-01-01 \
  --rebalance monthly
```

This writes a saved run under `runs/portfolio/` with metrics, equity, weights, trades, and optionally a report.

## 3. Try Common Allocation Models

A few standard starting points:

Inverse volatility:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model inverse_vol \
  --lookback 63 \
  --rebalance monthly
```

Risk parity:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model risk_parity \
  --lookback 120 \
  --covariance-method shrinkage \
  --rebalance monthly
```

Minimum variance:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model min_variance \
  --lookback 120 \
  --covariance-method ewma \
  --ewma-lambda 0.94
```

Momentum:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model momentum \
  --lookback 126 \
  --rebalance monthly
```

## 4. Run A Fixed-Weight Portfolio

When you already know the target allocation:

```bash
quantlab portfolio backtest \
  --symbols SPY,BND,SGOV \
  --model fixed_weight \
  --weights '{"SPY":0.60,"BND":0.30,"SGOV":0.10}' \
  --start 2015-01-01
```

This is useful for policy portfolios, reference blends, and benchmark alternatives.

## 5. Add Practical Constraints

QuantLab can apply policy controls without changing the model code itself.

Example with caps and turnover control:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model risk_parity \
  --lookback 120 \
  --max-weight 0.40 \
  --max-turnover 0.30 \
  --min-cash 0.05 \
  --rebalance monthly
```

Example with asset-class caps:

```bash
quantlab portfolio backtest \
  --universe sector_etfs \
  --model equal_weight \
  --asset-class-caps '{"us_equity_sector":0.60}'
```

Other useful controls:

- `--execution-lag`
- `--slippage`
- `--min-rebalance-drift`
- `--allow-leverage`
- `--max-gross-exposure`
- `--cash-return-mode`

## 6. Build A Multifactor Portfolio

If you already ran factor optimization, use the saved factor weights directly:

```bash
quantlab portfolio backtest \
  --universe sector_etfs \
  --model multifactor \
  --factor-weights <factor-run-id> \
  --factor-weighting top_k \
  --lookback 252 \
  --rebalance monthly
```

You can also pass the JSON file path:

```bash
quantlab portfolio backtest \
  --universe sector_etfs \
  --model multifactor \
  --factor-weights runs/factor/<factor-run-id>/factor_weights.json
```

Supported multifactor weighting modes include:

- `top_k`
- `top_quantile`
- `softmax`
- `score_weighted`

## 7. Try Regime-Aware And Trend-Filtered Models

Trend filter around momentum:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model momentum_trend \
  --lookback 126
```

Regime-aware switching:

```bash
quantlab portfolio backtest \
  --universe core_etfs \
  --model regime_aware \
  --lookback 120
```

These are useful when you want dynamic behavior rather than one static allocation rule.

## 8. Run A Walk-Forward Sweep

Use `sweep` to compare models and settings out of sample:

```bash
quantlab portfolio sweep \
  --universe core_etfs \
  --models equal_weight,inverse_vol,risk_parity,momentum \
  --lookbacks 63,126,252 \
  --rebalances monthly,quarterly \
  --slippages 5,10 \
  --train-window 756 \
  --test-window 252
```

For multifactor candidates:

```bash
quantlab portfolio sweep \
  --universe sector_etfs \
  --models multifactor \
  --factor-weights <factor-run-id> \
  --factor-weighting top_k,score_weighted
```

The sweep saves ranked candidate results for later comparison.

## 9. Inspect Saved Portfolio Runs

List portfolio runs:

```bash
quantlab portfolio runs
```

Filter and sort them:

```bash
quantlab portfolio runs --filter risk_parity,core_etfs --sort sharpe
```

Reopen a saved report:

```bash
quantlab portfolio report --run 2026-05-07T14-30_core_etfs_risk_parity
```

## 10. Inspect The Actual Portfolio Selections

For multifactor or ranking-based portfolios, inspect the saved constituent rationale:

```bash
quantlab portfolio constituents --run <portfolio-run-id> --date latest --limit 25
```

This helps answer:

- Which assets were selected
- Their rank and composite score
- Pre-policy versus final weights
- Implied trade direction and trade size

## 11. A Practical Portfolio Loop

One reliable loop looks like this:

```bash
quantlab data ingest --universe core_etfs --source yahoo --start 2010-01-01
quantlab portfolio backtest --universe core_etfs --model equal_weight --start 2015-01-01
quantlab portfolio backtest --universe core_etfs --model risk_parity --lookback 120 --max-weight 0.40 --max-turnover 0.30
quantlab portfolio sweep --universe core_etfs --models equal_weight,inverse_vol,risk_parity --lookbacks 63,126,252 --train-window 756 --test-window 252
quantlab portfolio runs --sort sharpe
```

## 12. Practical Notes

- Start with `equal_weight` so you always have a simple baseline.
- Use `sweep` when comparing design choices, not just when tuning parameters.
- Add slippage, lag, and turnover caps earlier than feels comfortable if you want realistic results.
- Inspect constituent history for multifactor portfolios before trusting the headline Sharpe.
- Run `quantlab risk simulate` on promising portfolio runs before treating them as deployable.
