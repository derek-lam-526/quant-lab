"""Calibrated Markov regime-switching simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quantlab.risk_lab.monte_carlo import make_rng, validate_returns


@dataclass
class RegimeCalibration:
    """Two-state benchmark-trend regime calibration."""

    transition_matrix: np.ndarray
    initial_probabilities: np.ndarray
    regime_returns: dict[str, np.ndarray]
    regime_counts: dict[str, int]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "states": ["bull", "bear"],
            "transition_matrix": self.transition_matrix.tolist(),
            "initial_probabilities": self.initial_probabilities.tolist(),
            "regime_counts": self.regime_counts,
            "warnings": self.warnings,
        }


def calibrate_two_state_regimes(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    sma_window: int = 200,
    min_regime_obs: int = 10,
) -> RegimeCalibration:
    """Calibrate bull/bear states from benchmark price versus moving average."""
    r = validate_returns(returns)
    b = validate_returns(benchmark_returns)
    if r.ndim != 1 or b.ndim != 1:
        raise ValueError("regime calibration expects 1D strategy and benchmark returns")
    if len(r) != len(b):
        n = min(len(r), len(b))
        r = r[-n:]
        b = b[-n:]

    bench_prices = np.cumprod(1 + b)
    states = np.zeros(len(b), dtype=int)
    warnings: list[str] = []
    if len(b) < sma_window:
        warnings.append(
            "Insufficient history for SMA regime split; using benchmark median return split"
        )
        states = np.where(b >= np.median(b), 0, 1)
    else:
        for i in range(len(b)):
            if i < sma_window - 1:
                states[i] = 0
            else:
                sma = float(np.mean(bench_prices[i - sma_window + 1 : i + 1]))
                states[i] = 0 if bench_prices[i] >= sma else 1

    transition_counts = np.ones((2, 2), dtype=float)
    for prev, nxt in zip(states[:-1], states[1:]):
        transition_counts[prev, nxt] += 1
    transition_matrix = transition_counts / transition_counts.sum(axis=1, keepdims=True)
    initial_probabilities = np.bincount(states, minlength=2).astype(float)
    initial_probabilities = initial_probabilities / initial_probabilities.sum()

    regime_returns = {
        "bull": r[states == 0],
        "bear": r[states == 1],
    }
    regime_counts = {k: int(len(v)) for k, v in regime_returns.items()}
    for name, count in regime_counts.items():
        if count < min_regime_obs:
            warnings.append(
                f"{name} regime has only {count} observations; simulation reliability is low"
            )

    return RegimeCalibration(
        transition_matrix=transition_matrix,
        initial_probabilities=initial_probabilities,
        regime_returns=regime_returns,
        regime_counts=regime_counts,
        warnings=warnings,
    )


def simulate_regime_switching(
    returns_bull: np.ndarray,
    returns_bear: np.ndarray,
    n_sims: int,
    T: int,  # noqa: N803 - kept for backwards-compatible keyword callers.
    p_bull_bull: float = 0.95,
    p_bear_bear: float = 0.90,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    transition_matrix: np.ndarray | None = None,
    initial_probabilities: np.ndarray | None = None,
) -> np.ndarray:
    """
    Simulate returns from a two-state Markov chain.

    The old ``p_bull_bull``/``p_bear_bear`` parameters remain supported for
    CLI compatibility. New callers should pass a calibrated transition matrix.
    """
    bull = validate_returns(returns_bull, min_obs=2)
    bear = validate_returns(returns_bear, min_obs=2)
    if bull.ndim != 1 or bear.ndim != 1:
        raise ValueError("regime switching expects 1D bull and bear return arrays")
    if n_sims <= 0 or T <= 0:
        raise ValueError("n_sims and T must be positive")

    trans = np.asarray(
        transition_matrix
        if transition_matrix is not None
        else [[p_bull_bull, 1 - p_bull_bull], [1 - p_bear_bear, p_bear_bear]],
        dtype=float,
    )
    if trans.shape != (2, 2) or np.any(trans < 0):
        raise ValueError("transition_matrix must be a non-negative 2x2 matrix")
    trans = trans / trans.sum(axis=1, keepdims=True)
    init = np.asarray(
        initial_probabilities if initial_probabilities is not None else [0.8, 0.2],
        dtype=float,
    )
    init = init / init.sum()

    gen = make_rng(seed, rng)
    sims = np.zeros((n_sims, T), dtype=float)
    samples = [bull, bear]
    for s in range(n_sims):
        state = int(gen.choice([0, 1], p=init))
        for t in range(T):
            sims[s, t] = float(gen.choice(samples[state]))
            state = int(gen.choice([0, 1], p=trans[state]))
    return sims
