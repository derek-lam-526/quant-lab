"""Template for adding a deterministic historical stress scenario."""

from __future__ import annotations

from quantlab.risk_lab.scenarios import StressScenario


CUSTOM_STRESS_SCENARIO_ID = "custom_rate_panic"

CUSTOM_STRESS_SCENARIO = StressScenario(
    name="Custom Rate Panic",
    start_date="2022-01-03",
    end_date="2022-10-14",
    description="Example custom scenario covering a rising-rate drawdown window.",
)


# Add this to HISTORICAL_SCENARIOS in src/quantlab/risk_lab/scenarios.py:
# HISTORICAL_SCENARIOS[CUSTOM_STRESS_SCENARIO_ID] = CUSTOM_STRESS_SCENARIO
