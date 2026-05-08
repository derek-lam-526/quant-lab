"""Template for a custom risk simulation method.

Typical integration points:

1. Add the simulation function to `src/quantlab/risk_lab/monte_carlo.py` or a new helper module.
2. Add a RiskMethodDefinition in `src/quantlab/risk_lab/registry.py`.
3. Add a method branch in `_generate_asset_return_paths()` in `src/quantlab/risk_lab/engine.py`.
"""

from __future__ import annotations

import numpy as np


def simulate_custom_shock_resample(
    returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    shock_probability: float = 0.02,
    shock_multiplier: float = 3.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Bootstrap returns and occasionally multiply negative returns to stress tails."""

    if returns.ndim == 1:
        returns = returns.reshape(-1, 1)
    if len(returns) == 0:
        raise ValueError("returns must not be empty")

    rng = rng or np.random.default_rng()
    horizon = horizon or len(returns)
    sample_idx = rng.integers(0, len(returns), size=(n_sims, horizon))
    sims = returns[sample_idx].astype(float)

    shock_mask = rng.random(size=sims.shape[:2]) < shock_probability
    for sim_idx, step_idx in np.argwhere(shock_mask):
        sims[sim_idx, step_idx] = np.where(
            sims[sim_idx, step_idx] < 0,
            sims[sim_idx, step_idx] * shock_multiplier,
            sims[sim_idx, step_idx],
        )

    return sims


# Registry snippet:
# SUPPORTED_RISK_METHODS["custom_shock_resample"] = RiskMethodDefinition(
#     name="custom_shock_resample",
#     description="Bootstrap with occasional amplified negative-return shocks.",
#     supported_modes=("replay", "returns"),
#     key_params=("sims", "seed", "shock_probability", "shock_multiplier"),
#     example={"method": "custom_shock_resample", "sims": 1000, "seed": 42},
# )
#
# Engine snippet:
# if method == "custom_shock_resample":
#     return simulate_custom_shock_resample(
#         returns,
#         n_sims,
#         horizon=horizon,
#         rng=rng,
#     ), diagnostics
