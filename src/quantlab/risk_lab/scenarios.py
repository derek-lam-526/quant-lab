"""
Historical and synthetic stress test scenarios.
Allows replaying historical shocks or simulating sudden synthetic shocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass
class StressScenario:
    name: str
    start_date: str
    end_date: str
    description: str

# Standard historical scenarios
HISTORICAL_SCENARIOS = {
    "black_monday": StressScenario(
        "Black Monday", "1987-10-14", "1987-10-30", "1987 Market Crash"
    ),
    "dot_com": StressScenario("Dot-Com Crash", "2000-03-01", "2002-10-09", "Tech bubble burst"),
    "gfc": StressScenario(
        "Global Financial Crisis", "2007-10-09", "2009-03-09", "Subprime mortgage crisis"
    ),
    "euro_debt": StressScenario(
        "European Debt Crisis", "2011-04-15", "2011-10-04", "Sovereign debt crisis"
    ),
    "covid": StressScenario("COVID-19 Crash", "2020-02-19", "2020-03-23", "Global pandemic shock"),
    "rate_shock": StressScenario(
        "2022 Rate Shock", "2022-01-01", "2022-10-12", "Inflation and rapid rate hikes"
    ),
}

def apply_historical_scenario(equity_curve: pl.DataFrame, scenario_id: str) -> pl.DataFrame | None:
    """
    Extracts the portion of the equity curve that overlaps with the historical scenario.
    Returns a normalized equity curve starting at 1.0, or None if no overlap.
    """
    if scenario_id not in HISTORICAL_SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_id}")
        
    scenario = HISTORICAL_SCENARIOS[scenario_id]
    
    # Filter the dates
    df = equity_curve.filter(
        (pl.col("timestamp") >= pl.lit(scenario.start_date).str.to_datetime()) &
        (pl.col("timestamp") <= pl.lit(scenario.end_date).str.to_datetime())
    )
    
    if len(df) < 2:
        return None
        
    # Normalize to 1.0 at start of scenario
    start_val = df["portfolio_value"][0]
    bench_start = df["benchmark_value"][0]
    
    return df.with_columns([
        (pl.col("portfolio_value") / start_val).alias("portfolio_value"),
        (pl.col("benchmark_value") / bench_start).alias("benchmark_value"),
    ])

def generate_synthetic_shock(
    returns: pl.Series,
    shock_pct: float = -0.20,
    recovery_days: int = 60,
    seed: int | None = None,
) -> pl.Series:
    """
    Simulates a sudden shock drop of `shock_pct` on day 1, followed by a linear 
    drift/recovery over `recovery_days`.
    """
    n = len(returns)
    shocked = np.array(returns.to_list())
    
    # Inject shock at a random point in the middle
    if n > recovery_days + 10:
        rng = np.random.default_rng(seed)
        shock_idx = rng.integers(5, n - recovery_days - 5)
        shocked[shock_idx] = shock_pct
        
        # Smooth recovery
        recovery_drift = abs(shock_pct) / recovery_days
        for i in range(1, recovery_days + 1):
            shocked[shock_idx + i] += recovery_drift
            
    return pl.Series(shocked)
