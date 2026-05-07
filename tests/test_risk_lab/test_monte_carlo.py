from __future__ import annotations

import numpy as np
import pytest

from quantlab.risk_lab.monte_carlo import (
    simulate_bootstrap,
    simulate_garch,
    simulate_gaussian_copula,
    simulate_heston_scenario,
    simulate_stationary_bootstrap,
    validate_returns,
)
from quantlab.risk_lab.regime_sim import calibrate_two_state_regimes, simulate_regime_switching


def _returns(n: int = 240, k: int = 3) -> np.ndarray:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0004, 0.01, size=(n, 1))
    noise = rng.normal(0, 0.004, size=(n, k))
    return base @ np.array([[1.0, 0.6, -0.2]])[:, :k] + noise


def test_bootstrap_is_seed_reproducible() -> None:
    r = _returns()
    a = simulate_bootstrap(r, 4, block_size=5, seed=42)
    b = simulate_bootstrap(r, 4, block_size=5, seed=42)

    np.testing.assert_allclose(a, b)
    assert a.shape == (4, len(r), 3)


def test_stationary_bootstrap_preserves_shape_for_portfolio_returns() -> None:
    r = _returns()[:, 0]
    sims = simulate_stationary_bootstrap(r, 5, avg_block_size=12, horizon=50, seed=1)

    assert sims.shape == (5, 50)


def test_copula_repairs_correlation_and_returns_valid_shape() -> None:
    r = _returns()
    r[:, 1] = r[:, 0] * 0.99

    sims = simulate_gaussian_copula(r, 3, horizon=40, seed=2)

    assert sims.shape == (3, 40, 3)
    assert np.all(np.isfinite(sims))


def test_garch_and_heston_scenarios_return_diagnostics() -> None:
    r = _returns()

    garch_sims, garch_diag = simulate_garch(r, 2, horizon=30, seed=3)
    heston_sims, heston_diag = simulate_heston_scenario(r, 2, horizon=30, seed=3)

    assert garch_sims.shape == (2, 30, 3)
    assert "model" in garch_diag
    assert heston_sims.shape == (2, 30, 3)
    assert heston_diag["model"] == "heston_scenario"


def test_regime_calibration_feeds_seeded_markov_simulation() -> None:
    r = _returns()[:, 0]
    b = r + np.linspace(0.001, -0.001, len(r))
    cal = calibrate_two_state_regimes(r, b, sma_window=50)

    sims_a = simulate_regime_switching(
        cal.regime_returns["bull"],
        cal.regime_returns["bear"],
        4,
        60,
        transition_matrix=cal.transition_matrix,
        initial_probabilities=cal.initial_probabilities,
        seed=11,
    )
    sims_b = simulate_regime_switching(
        cal.regime_returns["bull"],
        cal.regime_returns["bear"],
        4,
        60,
        transition_matrix=cal.transition_matrix,
        initial_probabilities=cal.initial_probabilities,
        seed=11,
    )

    np.testing.assert_allclose(sims_a, sims_b)
    assert sims_a.shape == (4, 60)


def test_invalid_returns_fail_loudly() -> None:
    with pytest.raises(ValueError, match="NaN|infinite"):
        validate_returns(np.array([0.01, np.nan] * 20))
