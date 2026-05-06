# QuantLab Professional Strategy Development Guide

Welcome to the QuantLab Developer Guide. This tutorial provides a deep dive into the architecture of QuantLab and explains exactly how to engineer sophisticated quantitative models.

QuantLab is split into two primary execution paradigms:
1. **Portfolio Lab**: Low-frequency, cross-sectional portfolio allocation. Ideal for monthly/quarterly rebalancing strategies (e.g., Risk Parity, Mean-Variance).
2. **Trading Lab**: High-frequency, path-dependent active trading. Ideal for daily or intraday signal-driven strategies (e.g., Statistical Arbitrage, Trend Following).

---

## 1. Developing a Portfolio Allocation Strategy

Portfolio strategies are cross-sectional models. They do not emit "Buy" or "Sell" orders directly; instead, they define **Target Weights**. The framework automatically handles the underlying capital allocation, rebalancing frequency, and drift.

### Core Architecture
To create a portfolio strategy, you must inherit from `AllocationModel`. You must define:
1. `name`: A property that returns the unique string identifier for the model.
2. `fit(self, prices: pl.DataFrame) -> dict[str, float]`: The core logic method.

### How Rebalancing Works
- **Input**: The `prices` DataFrame contains the exact historical `adjusted_close` prices up to the exact moment of rebalancing.
- **Output**: You return a dictionary mapping `symbol` -> `target_weight`. (e.g., `{"SPY": 0.6, "TLT": 0.4}`).
- **Execution**: The `portfolio_lab` engine will automatically compute the exact number of shares to buy/sell to achieve your target weights, factoring in cash balances and fractional shares.

### Example: Custom Inverse Volatility Model
Create `src/quantlab/portfolio_lab/models/custom_strategy.py`:

```python
from __future__ import annotations
import polars as pl
import numpy as np
from quantlab.portfolio_lab.models.base import AllocationModel

class InverseVolatilityModel(AllocationModel):
    def __init__(self, lookback: int = 60):
        self.lookback = lookback  # Configurable parameter

    @property
    def name(self) -> str:
        return "inverse_volatility"

    def fit(self, prices: pl.DataFrame) -> dict[str, float]:
        # 1. Compute Returns
        # The base class provides _returns() helper to extract a numpy array of returns
        returns, cols = self._returns(prices)
        
        # 2. Slice History
        # We only care about the most recent `lookback` days for our volatility calculation.
        recent_returns = returns[-self.lookback:]
        
        # 3. Calculate Strategy Metrics
        # Assets with high volatility get lower weights. 
        vols = np.std(recent_returns, axis=0)
        inv_vols = 1.0 / (vols + 1e-8)  # Add epsilon to prevent division by zero
        
        # 4. Normalize Weights
        # Weights must sum to ~1.0 for a fully invested, cash-neutral portfolio.
        weights = inv_vols / np.sum(inv_vols)
        
        # 5. Return Allocation
        return dict(zip(cols, weights.tolist()))
```

Once saved, register it in `src/quantlab/portfolio_lab/models/__init__.py`.

---

## 2. Developing an Active Trading Strategy

Active trading strategies are path-dependent. Unlike portfolio models which rebalance periodically, active trading strategies generate signals **every single day** across the entire universe simultaneously using lightning-fast vectorization.

### Core Architecture
To create a trading strategy, inherit from `TradingStrategy` and define:
1. `name`: A property returning the strategy identifier.
2. `generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]`: The vectorized signal engine.

### How Trade Execution Works
- **Signals**: You must output a DataFrame where the values are your target allocation size (-1.0 to 1.0). 
    - `1.0` = 100% Long
    - `-0.5` = 50% Short
    - `0.0` = Liquidate / Move to Cash
- **Execution Lag**: In `run_active_backtest()`, the framework natively applies an **Execution Lag**. If your logic generates a `1.0` Buy signal using data up to the close of Day $T$, the engine simulates executing that trade at the close of Day $T+1$ to prevent lookahead bias.
- **Transaction Costs**: The backtester automatically monitors changes in your signals. If you flip from `1.0` to `-1.0`, it logs a 200% turnover trade and deducts exact transaction fee basis points from your equity curve.
- **Indicators Output**: You must also return a dictionary of indicator DataFrames so the Interactive Trading Dashboard can plot your exact signals over candlestick charts.

### Example: Vectorized SMA Crossover
Create `src/quantlab/trading_lab/strategies/sma_crossover.py`:

```python
from __future__ import annotations
import polars as pl
from quantlab.trading_lab.strategies.base import TradingStrategy

class SmaCrossoverStrategy(TradingStrategy):
    def __init__(self, fast: int = 50, slow: int = 200, allow_shorts: bool = False):
        self.fast = fast
        self.slow = slow
        self.allow_shorts = allow_shorts

    @property
    def name(self) -> str:
        return "sma_crossover"

    def generate_signals(self, prices: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
        # Import sophisticated Polars expressions from the Indicator Library
        from quantlab.indicators import sma
        
        cols = [c for c in prices.columns if c != "timestamp"]
        exprs = []
        indicators = {}
        
        for c in cols:
            # 1. Compute Indicators natively in Polars (Rust engine)
            fast_ma = sma(c, window=self.fast)
            slow_ma = sma(c, window=self.slow)
            
            # 2. Define Trade Logic
            long_cond = fast_ma > slow_ma
            short_cond = fast_ma < slow_ma
            
            # 3. Generate Signals
            # Maps condition to -> Target Exposure (-1.0, 0.0, or 1.0)
            if self.allow_shorts:
                signal = pl.when(long_cond).then(1.0).when(short_cond).then(-1.0).otherwise(0.0)
            else:
                signal = pl.when(long_cond).then(1.0).otherwise(0.0)
                
            exprs.append(signal.alias(c))
            
            # 4. Expose Indicators for the Dashboard
            # These values will be graphed dynamically over the candlesticks
            ind_df = prices.select([
                "timestamp",
                pl.col(c).alias("price"),
                fast_ma.alias("fast_ma"),
                slow_ma.alias("slow_ma")
            ])
            indicators[c] = ind_df
            
        # 5. Compile the highly optimized Matrix of Signals
        signals_df = prices.select(["timestamp"] + exprs)
        
        return signals_df, indicators
```

Run your new strategy via CLI:
```bash
quantlab trading run --strategy sma_crossover --universe core_etfs --shorts
```

---

## 3. Creating Custom Risk Stress Scenarios

The Risk Lab allows you to run deterministic historical crash scenarios or synthetic shocks against any saved backtest run. 

### Adding a Historical Crash
Open `src/quantlab/risk_lab/scenarios.py`. The framework uses a dictionary called `HISTORICAL_SCENARIOS`. To add a new crisis, instantiate a new `StressScenario`:

```python
HISTORICAL_SCENARIOS = {
    "gfc": StressScenario("Great Financial Crisis", "2007-10-09", "2009-03-09", "Global market crash."),
    "covid": StressScenario("COVID-19 Crash", "2020-02-19", "2020-03-23", "Pandemic shock"),
    
    # -> Adding the 2022 Fed Rate Hike Shock
    "rate_shock": StressScenario("2022 Rate Hike Shock", "2022-01-01", "2022-10-14", "Aggressive inflation control."),
}
```

The Risk Lab will automatically isolate the exact dates of the scenario and compute Max Drawdown, Beta, and Recovery metrics for your strategy.
```bash
quantlab risk stress --run [RUN_ID] --scenario rate_shock
```

---

## 4. Expanding the Monte Carlo Probabilistic Engine

QuantLab natively supports Bootstrapping, Parametric Normal, and Gaussian Copula simulations. To add an entirely new statistical method, modify `src/quantlab/risk_lab/monte_carlo.py`.

### How MC Evaluation Works
The Monte Carlo engine expects a function that takes a 1D array of historical portfolio returns and outputs a 2D array of simulated daily returns `(n_sims, T)`.

```python
def simulate_fat_tails(returns: np.ndarray, n_sims: int, T: int = 252) -> np.ndarray:
    """Simulate paths using a Cauchy Distribution to model extreme fat tails."""
    from scipy.stats import cauchy
    
    # 1. Fit the historical returns to a distribution
    loc, scale = cauchy.fit(returns)
    
    # 2. Generate an entire matrix of random paths
    # n_sims = Number of Parallel Universes
    # T = Trading days into the future (default 252)
    random_returns = cauchy.rvs(loc=loc, scale=scale, size=(n_sims, T))
    return random_returns
```

Once the return paths are generated, `evaluate_paths()` automatically computes the 5th and 95th percentiles of terminal wealth and VaR (Value at Risk).

## Summary
QuantLab provides incredible power right out of the box. By cleanly separating target generation (`fit` / `generate_signals`) from execution logic (Turnover, Lag, Transaction Costs), you can focus entirely on developing pure alpha strategies.
