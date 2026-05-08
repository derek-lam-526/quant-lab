# Risk Assessment Workflow Guide

This guide covers the risk side of QuantLab after you already have a saved portfolio run:

1. Run a portfolio backtest and save the run id.
2. Stress the run with replay-based simulations.
3. Check deterministic historical and synthetic shocks.
4. Use Monte Carlo tools for return-level path analysis.
5. Run a regime-switching simulation when benchmark state matters.

## 1. Start From A Saved Portfolio Run

Risk workflows operate on an existing portfolio backtest.

Example:

```bash
quantlab portfolio backtest --universe core_etfs --model risk_parity --lookback 120
```

Then list runs and grab the saved run id:

```bash
quantlab portfolio runs
```

## 2. Run The Main Risk Simulation Workflow

The best default risk command is `simulate`:

```bash
quantlab risk simulate --run <portfolio-run-id>
```

By default it uses:

- `stationary_bootstrap`
- `auto` mode
- 1,000 simulations

`auto` mode will use replay simulation when the saved portfolio metadata is rich enough, and fall back to return-level simulation if it is not.

## 3. Choose A Specific Simulation Method

A few common examples:

Bootstrap:

```bash
quantlab risk simulate --run <portfolio-run-id> --method bootstrap --sims 1000 --seed 42
```

Block bootstrap:

```bash
quantlab risk simulate --run <portfolio-run-id> --method block_bootstrap --block-size 20 --sims 1000
```

Gaussian copula:

```bash
quantlab risk simulate --run <portfolio-run-id> --method gaussian_copula --sims 500
```

Regime simulation:

```bash
quantlab risk simulate --run <portfolio-run-id> --method regime --sims 1000
```

GARCH:

```bash
quantlab risk simulate --run <portfolio-run-id> --method garch --sims 500
```

## 4. Force Replay Or Returns Mode

If you want to control the simulation mode explicitly:

Replay the strategy through simulated asset paths:

```bash
quantlab risk simulate --run <portfolio-run-id> --mode replay
```

Use return-level simulation only:

```bash
quantlab risk simulate --run <portfolio-run-id> --mode returns
```

Replay mode is usually the better choice when available because it preserves more of the actual portfolio construction logic.

## 5. Review The Saved Risk Artifacts

Each `risk simulate` run writes a dedicated artifact folder beneath the portfolio run.

Typical outputs include:

- `risk_summary.json`
- `risk_calibration.json`
- `risk_metrics.parquet`
- `risk_paths_sample.parquet`
- `report.html` when report generation is enabled

These are the first fields worth checking in the summary:

- Probability of loss
- Median terminal wealth
- 5th and 1st percentile wealth
- Expected shortfall wealth
- Probability of deep drawdown
- Median max drawdown
- Median turnover and rebalance cost

## 6. Run A Historical Stress Test

Use `stress` for deterministic scenario analysis:

```bash
quantlab risk stress --run <portfolio-run-id> --scenario gfc
```

Other built-in scenarios include:

- `covid`
- `dot_com`
- `black_monday`
- `euro_debt`
- `rate_shock`

If the run history does not overlap the chosen scenario, the command will tell you.

## 7. Run A Synthetic Shock

For a direct one-off downside test:

```bash
quantlab risk stress --run <portfolio-run-id> --scenario synthetic --shock -0.20
```

This is useful when you want to ask a narrower question such as:

- What does a 20% shock plus recovery look like?
- How does a defensive portfolio handle a faster drop?

## 8. Run The Simpler Monte Carlo Command

`simulate` is the richer workflow, but `montecarlo` is still handy for quick return-path checks:

```bash
quantlab risk montecarlo --run <portfolio-run-id> --method permutation --sims 1000
```

Other quick options:

```bash
quantlab risk montecarlo --run <portfolio-run-id> --method bootstrap --sims 1000
quantlab risk montecarlo --run <portfolio-run-id> --method normal --sims 1000
quantlab risk montecarlo --run <portfolio-run-id> --method t --sims 1000
```

If the saved run has enough weight history and local bar data, `copula` is available too:

```bash
quantlab risk montecarlo --run <portfolio-run-id> --method copula --sims 500
```

This command saves simulated equity paths back into the portfolio run folder.

## 9. Run A Regime-Switching Monte Carlo Check

If you want a simpler bull-versus-bear transition test:

```bash
quantlab risk regime --run <portfolio-run-id> --sims 1000 --duration 252
```

This uses benchmark behavior to split history into bull and bear buckets, then simulates paths with a Markov-style regime process.

It is especially useful when:

- Benchmark state matters more than cross-asset distribution fitting
- You want a simpler sanity check beside the richer `risk simulate --method regime`

## 10. A Practical Risk Loop

One solid workflow for a promising portfolio run:

```bash
quantlab portfolio backtest --universe core_etfs --model risk_parity --lookback 120
quantlab portfolio runs
quantlab risk simulate --run <portfolio-run-id> --method stationary_bootstrap --sims 1000 --seed 42
quantlab risk stress --run <portfolio-run-id> --scenario gfc
quantlab risk stress --run <portfolio-run-id> --scenario synthetic --shock -0.20
quantlab risk regime --run <portfolio-run-id> --sims 1000 --duration 252
```

## 11. Practical Notes

- Start with `risk simulate`; it is the strongest default command.
- Use `stress` for named historical episodes and synthetic one-off shocks.
- Use `montecarlo` when you want a lighter-weight return-path check.
- Compare replay and return-level modes if you suspect portfolio logic is a major driver of path behavior.
- Treat a strong backtest without a risk pass as unfinished research.
