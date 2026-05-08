# QuantLab Developer Tutorial

This tutorial is the practical companion to `README.md`. The README is the front door for installation, CLI reference, and configuration. This guide focuses on how to work inside the codebase when you want to add your own quant research ideas.

QuantLab is a local, CLI-first research platform. Most users will interact with it through `quantlab`, but the project is intentionally editable: custom allocation models, factors, alpha configs, active trading strategies, indicators, risk methods, stress scenarios, and data sources can all be added in Python or YAML.

## 1. Mental Model

QuantLab is organized around research workflows:

| Workflow | CLI group | Main code area | Typical output |
|---|---|---|---|
| Data ingestion and inspection | `quantlab data` | `src/quantlab/qdata/` | Parquet bars under `data/` |
| Portfolio allocation backtests | `quantlab portfolio` | `src/quantlab/portfolio_lab/` | Saved runs under `runs/portfolio/` |
| Factor research | `quantlab factor` | `src/quantlab/factor_lab/` | Factor panels, notebooks, reports |
| Alpha experiments | `quantlab alpha` | `src/quantlab/alpha_lab/` | End-to-end alpha run artifacts |
| Risk simulation and stress tests | `quantlab risk` | `src/quantlab/risk_lab/` | Risk reports and simulation artifacts |
| Active trading backtests | `quantlab trading` | `src/quantlab/trading_lab/` | Trading runs, trades, and reports |
| Saved run utilities | `quantlab runs` | `src/quantlab/cli/runs_commands.py` | Report opening and run cleanup |

Saved runs keep their full directory names as canonical IDs. Run tables also show compact short handles such as `p-k9x2m`, `f-4zd8q`, `t-3ab91`, and `a-m72qx`. You can use either the full run ID, a unique partial ID, the short ID, or the run directory path in most follow-up commands.

```bash
quantlab portfolio runs
quantlab risk simulate --run p-k9x2m
quantlab runs open p-k9x2m
quantlab runs open f-4zd8q --path-only
```

## 2. Local Developer Setup

The project requires Python 3.12 or newer. The maintainer commonly uses Conda, and `uv` is also supported because dependencies are declared in `pyproject.toml`.

Conda setup:

```bash
conda create -n quantlab python=3.12
conda activate quantlab
python -m pip install -e ".[dev]"
```

`uv` setup:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Useful checks while developing:

```bash
quantlab --help
pytest
ruff check src tests
mypy src
```

If you use Alpaca data, copy `.env.example` to `.env` and set the Alpaca credentials there.

## 3. Start From Templates

Copyable templates live in `templates/`. They are intentionally outside `src/quantlab/`, so they do not become live code until you copy and register them.

| What you want to add | Start here | Usual target |
|---|---|---|
| Portfolio allocation model | `templates/python/portfolio_model_template.py` | `src/quantlab/portfolio_lab/models/` |
| Active trading strategy | `templates/python/trading_strategy_template.py` | `src/quantlab/trading_lab/strategies/` |
| Factor | `templates/python/factor_template.py` | `src/quantlab/factor_lab/registry.py` and `library.py` |
| Indicator | `templates/python/indicator_template.py` | `src/quantlab/indicators/` |
| Risk method | `templates/python/risk_method_template.py` | `src/quantlab/risk_lab/` |
| Stress scenario | `templates/python/stress_scenario_template.py` | `src/quantlab/risk_lab/scenarios.py` |
| Data source | `templates/python/data_source_template.py` | `src/quantlab/qdata/sources/` |
| Universe config | `templates/configs/universe_template.yaml` | `configs/universes/` |
| Alpha experiment config | `templates/configs/alpha_experiment_template.yaml` | `configs/alpha/` |
| Factor run config | `templates/configs/factor_run_template.yaml` | `configs/factor/` |

A good extension workflow is:

1. Copy the closest template.
2. Rename the class, function, config name, and identifiers.
3. Register the new object in the files listed by the template.
4. Add a narrow test in `tests/`.
5. Run the smallest realistic CLI command first.

## 4. Data First

Most workflows expect a local Parquet data lake. Start with daily Yahoo data unless you need Alpaca intraday bars.

```bash
quantlab universes
quantlab data ingest --universe core_etfs --source yahoo --start 2010-01-01
quantlab data coverage --universe core_etfs
quantlab data validate --universe core_etfs
```

QuantLab uses medallion-style layers:

| Layer | Use it when |
|---|---|
| `bronze` | Default user-facing layer for canonical bars. Use this most of the time. |
| `silver` | Cleaned or adjusted intermediate data when the workflow supports it. |
| `gold` | Advanced derived outputs, features, or signals. Treat as internal unless a command explicitly expects it. |

You can inspect the lake with SQL:

```bash
quantlab data query "SELECT symbol, COUNT(*) AS bars FROM bronze_bars GROUP BY symbol"
```

## 5. Add A Portfolio Allocation Model

Portfolio models are cross-sectional allocation models. They do not emit trade orders directly. They receive a wide price matrix and return target weights.

The interface lives in `src/quantlab/portfolio_lab/models/base.py`:

```python
class AllocationModel(ABC):
    @abstractmethod
    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...
```

Example custom model:

```python
from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.portfolio_lab.models.base import AllocationModel


class CustomInverseVolModel(AllocationModel):
    def __init__(self, lookback: int = 60) -> None:
        self.lookback = lookback

    @property
    def name(self) -> str:
        return "custom_inverse_vol"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        returns, symbols = self._returns(prices)
        recent = returns[-self.lookback :]
        vol = np.nanstd(recent, axis=0)
        inv_vol = 1.0 / np.maximum(vol, 1e-8)
        weights = inv_vol / inv_vol.sum()
        return dict(zip(symbols, weights.tolist()))
```

To make it available from the CLI:

1. Save it under `src/quantlab/portfolio_lab/models/custom_inverse_vol.py`.
2. Export it from `src/quantlab/portfolio_lab/models/__init__.py`.
3. Add it to the `model_map` in `src/quantlab/cli/portfolio_commands.py`.
4. Update the `--model` help string and any tests that assert CLI help.

Run it:

```bash
quantlab portfolio backtest --universe core_etfs --model custom_inverse_vol --lookback 60
quantlab portfolio runs
quantlab runs open p-k9x2m
```

Useful built-in portfolio models include `equal_weight`, `fixed_weight`, `inverse_vol`, `min_variance`, `risk_parity`, `momentum`, `momentum_trend`, `risk_parity_voltarget`, `regime_aware`, and `multifactor`.

## 6. Add A Factor

Factors are registered in `src/quantlab/factor_lab/registry.py` and computed in `src/quantlab/factor_lab/library.py`.

Each factor has two pieces:

| Piece | File | Purpose |
|---|---|---|
| `FactorDefinition` | `factor_lab/registry.py` | User-facing metadata and default `FactorSpec` factory |
| `compute_raw_factor` branch | `factor_lab/library.py` | Raw timestamp x symbol factor values |

Example registry entry:

```python
"quality_momentum": FactorDefinition(
    name="quality_momentum",
    description="Momentum adjusted by recent realized volatility.",
    default_spec=lambda lookback: FactorSpec(
        name="quality_momentum",
        lookback=lookback,
        params={"formula": "quality_momentum"},
    ),
    example_grid={"lookback": [63, 126, 252]},
),
```

Example raw calculation branch:

```python
if name == "quality_momentum":
    momentum = prices.select([rate_of_change(c, lb).alias(c) for c in cols])
    vol = prices.select([rolling_volatility(c, window=min(lb, 63)).alias(c) for c in cols])
    score = momentum.select(cols).to_numpy() / np.maximum(vol.select(cols).to_numpy(), 1e-8)
    return pl.concat(
        [prices.select("timestamp"), pl.DataFrame(score, schema=cols, orient="row")],
        how="horizontal",
    )
```

Then check discovery and run research:

```bash
quantlab alpha options factors
quantlab factor research --universe sector_etfs --factors quality_momentum
quantlab factor run --universe sector_etfs --factors quality_momentum,momentum,low_vol --optimize
```

For repeatable factor workflows, prefer YAML:

```bash
cp templates/configs/factor_run_template.yaml configs/factor/quality_momentum.yaml
quantlab factor run --config configs/factor/quality_momentum.yaml
quantlab factor runs
quantlab runs open f-4zd8q
```

## 7. Build An Alpha Experiment

Alpha experiments combine factor selection, scoring, bucket policy, portfolio policy, walk-forward validation, optional risk simulation, approval gates, and reporting into one YAML-driven workflow.

Start with a generated config:

```bash
quantlab alpha init \
  --universe sector_etfs \
  --output configs/alpha/sector_rotation.yaml \
  --template balanced_rotation
```

Validate before running:

```bash
quantlab alpha options
quantlab alpha validate --config configs/alpha/sector_rotation.yaml
quantlab alpha data-check --config configs/alpha/sector_rotation.yaml
```

Run and inspect:

```bash
quantlab alpha run --config configs/alpha/sector_rotation.yaml
quantlab alpha compare
quantlab alpha inspect --run a-m72qx --view scores
quantlab alpha inspect --run a-m72qx --view bucket --date latest
quantlab alpha report --run a-m72qx --open
```

When an alpha passes its approval gates, promote it:

```bash
quantlab alpha promote --run a-m72qx
```

Use `quantlab alpha schema --output docs/alpha_config.schema.json` when you want a machine-readable schema for editor validation or review.

## 8. Add An Active Trading Strategy

Trading strategies are path-dependent. They generate target exposures for every bar in the backtest. The trading backtester then applies execution lag, turnover, costs, and report generation.

The interface lives in `src/quantlab/trading_lab/strategies/base.py`:

```python
class TradingStrategy(ABC):
    @abstractmethod
    def generate_signals(
        self,
        prices: pl.DataFrame,
    ) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        ...
```

Signals are target exposures:

| Signal value | Meaning |
|---:|---|
| `1.0` | 100 percent long |
| `0.0` | cash or no position |
| `-1.0` | 100 percent short, when shorts are enabled and supported |

Example SMA crossover strategy:

```python
from __future__ import annotations

from typing import Any

import polars as pl

from quantlab.indicators import sma
from quantlab.trading_lab.strategies.base import TradingStrategy


class SmaCrossoverStrategy(TradingStrategy):
    def __init__(self, fast: int = 50, slow: int = 200, allow_shorts: bool = False) -> None:
        self.fast = fast
        self.slow = slow
        self.allow_shorts = allow_shorts

    @property
    def name(self) -> str:
        return "sma_crossover"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"fast": self.fast, "slow": self.slow, "allow_shorts": self.allow_shorts}

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        symbols = [c for c in prices.columns if c != "timestamp"]
        signal_exprs = []
        indicators: dict[str, pl.DataFrame] = {}

        for symbol in symbols:
            fast_ma = sma(symbol, window=self.fast)
            slow_ma = sma(symbol, window=self.slow)
            long_cond = fast_ma > slow_ma
            short_cond = fast_ma < slow_ma

            if self.allow_shorts:
                signal = pl.when(long_cond).then(1.0).when(short_cond).then(-1.0).otherwise(0.0)
            else:
                signal = pl.when(long_cond).then(1.0).otherwise(0.0)

            signal_exprs.append(signal.alias(symbol))
            indicators[symbol] = prices.select(
                [
                    "timestamp",
                    pl.col(symbol).alias("price"),
                    fast_ma.alias("fast_ma"),
                    slow_ma.alias("slow_ma"),
                ]
            )

        return prices.select(["timestamp"] + signal_exprs), indicators
```

To expose it through the CLI:

1. Save it under `src/quantlab/trading_lab/strategies/sma_crossover.py`.
2. Export it from `src/quantlab/trading_lab/strategies/__init__.py`.
3. Add it to strategy selection in `src/quantlab/cli/trading_commands.py`.
4. Update the strategy help text and tests.

Run it:

```bash
quantlab trading run --strategy sma_crossover --universe core_etfs --shorts
quantlab trading runs
quantlab trading report --run t-3ab91 --open
```

## 9. Extend Risk Workflows

Risk workflows usually start from a saved portfolio run:

```bash
quantlab portfolio runs
quantlab risk simulate --run p-k9x2m --method stationary_bootstrap --sims 1000
quantlab risk stress --run p-k9x2m --scenario gfc
```

### Add A Stress Scenario

Historical scenarios are registered in `src/quantlab/risk_lab/scenarios.py` through `HISTORICAL_SCENARIOS`.

```python
HISTORICAL_SCENARIOS["rate_shock_2022"] = StressScenario(
    "2022 Rate Shock",
    "2022-01-03",
    "2022-10-14",
    "Aggressive inflation and rate-hike drawdown period.",
)
```

Run it:

```bash
quantlab risk stress --run p-k9x2m --scenario rate_shock_2022
```

### Add A Simulation Method

Simulation method discovery lives in `src/quantlab/risk_lab/registry.py`. Implementation logic is split across risk modules such as `monte_carlo.py` and `engine.py`.

When adding a method:

1. Add a `RiskMethodDefinition` to `SUPPORTED_RISK_METHODS`.
2. Implement the simulation logic in the appropriate risk module.
3. Wire it into replay or returns mode in `src/quantlab/risk_lab/engine.py`.
4. Add a focused test for the method and at least one CLI-level smoke test.

Existing methods include `bootstrap`, `block_bootstrap`, `stationary_bootstrap`, `permutation`, `normal`, `t`, `gaussian_copula`, `t_copula`, `garch`, `heston`, and `regime`.

## 10. Add A Universe

Universes are YAML files under `configs/universes/`. They define a reusable symbol set, benchmark, source, start date, and optional constraints.

Start from the template:

```bash
cp templates/configs/universe_template.yaml configs/universes/my_universe.yaml
quantlab data ingest --universe my_universe --source yahoo
quantlab portfolio backtest --universe my_universe --model risk_parity
```

Keep universe names lowercase and CLI-friendly. The file basename is the name users pass to `--universe`.

## 11. Reports And Run Artifacts

Most research commands save artifacts under `runs/<lab>/<run-id>/`. Common files include:

| File type | Purpose |
|---|---|
| `report.html` | Main browser report for a saved run |
| Parquet files | Equity curves, returns, weights, trades, scores, bucket decisions |
| JSON files | Metrics, metadata, configs, optimized weights, approval status |
| Notebooks | Factor drilldowns where generated |

Use the cross-lab report opener to avoid copying paths:

```bash
quantlab runs open p-k9x2m
quantlab runs open a-m72qx --lab alpha
quantlab runs open f-4zd8q --path-only
```

Lab-specific report commands are also available:

```bash
quantlab portfolio report --run p-k9x2m --open
quantlab factor report --run f-4zd8q --open
quantlab trading report --run t-3ab91 --open
quantlab alpha report --run a-m72qx --open
```

`quantlab factor report` can regenerate a missing factor report from saved artifacts. For portfolio, trading, and alpha runs, rerun without `--no-report` if the report was skipped.

## 12. Testing Custom Work

Keep tests narrow at first. A useful pattern is:

```bash
pytest tests/test_factor_lab/ -v
pytest tests/test_portfolio_lab/ -v
pytest tests/test_cli/ -v
ruff check src tests
```

For a new extension, test at least:

| Extension | Minimum useful test |
|---|---|
| Portfolio model | `fit()` returns finite weights for a small synthetic price matrix |
| Trading strategy | `generate_signals()` returns timestamp plus expected symbol columns |
| Factor | Registry lookup works and `compute_factor_panel()` returns non-empty scores |
| Alpha config | `quantlab alpha validate --config ...` passes |
| Risk method | Simulation shape and basic finite outputs are correct |
| Universe | `load_universe("<name>")` returns expected symbols and benchmark |

When you change CLI registration, run the relevant help command:

```bash
quantlab portfolio backtest --help
quantlab factor run --help
quantlab trading run --help
quantlab alpha options
```

## 13. Practical Development Notes

- Prefer `bronze` data unless a command or experiment explicitly needs another layer.
- Use short run IDs in day-to-day work, but keep full run directories as the canonical artifact IDs.
- Use YAML configs for repeatable alpha and factor research.
- Register new objects in the CLI only after the underlying Python object works directly in a small test.
- Keep custom models deterministic where possible. Randomized methods should accept a seed.
- Add report metadata or parameters when a strategy has knobs that affect results.
- Use `--no-report` for fast iteration, then rerun without it before sharing results.

The fastest path for most new research is: create or ingest a universe, run factor research, turn promising factors into an alpha YAML, then compare the alpha against direct portfolio and trading backtests. QuantLab is built to make that loop short enough that you can follow your curiosity without losing reproducibility.
