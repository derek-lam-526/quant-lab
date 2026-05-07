"""
Monte Carlo simulation models for return- and asset-path risk analysis.

The functions in this module are deterministic when supplied a seed or
``numpy.random.Generator``. They validate inputs aggressively because risk
outputs should fail loudly when the calibration data is not fit for purpose.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


ArrayLikeReturns = np.ndarray


def make_rng(
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.random.Generator:
    """Return a generator without touching NumPy's global random state."""
    return rng if rng is not None else np.random.default_rng(seed)


def validate_returns(returns: ArrayLikeReturns, min_obs: int = 20) -> np.ndarray:
    """Return a finite float array shaped as 1D or 2D returns."""
    arr = np.asarray(returns, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("returns must be a 1D or 2D array")
    if arr.shape[0] < min_obs:
        raise ValueError(f"At least {min_obs} observations are required, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns contain NaN or infinite values")
    if np.any(arr <= -1.0):
        raise ValueError("returns contain values <= -100%, which cannot form valid price paths")
    return arr


def _as_2d(returns: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = validate_returns(returns)
    if arr.ndim == 1:
        return arr.reshape(-1, 1), True
    return arr, False


def _restore_dim(sims: np.ndarray, was_1d: bool) -> np.ndarray:
    return sims[:, :, 0] if was_1d else sims


def _horizon(returns: np.ndarray, horizon: int | None) -> int:
    h = returns.shape[0] if horizon is None else int(horizon)
    if h < 2:
        raise ValueError("horizon must be at least 2")
    return h


def _nearest_psd_corr(corr: np.ndarray) -> np.ndarray:
    corr = np.asarray(corr, dtype=float)
    if corr.ndim == 0:
        return np.array([[1.0]])
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = (corr + corr.T) / 2
    vals, vecs = np.linalg.eigh(corr)
    vals = np.clip(vals, 1e-8, None)
    psd = (vecs * vals) @ vecs.T
    diag = np.sqrt(np.clip(np.diag(psd), 1e-12, None))
    return psd / np.outer(diag, diag)


def simulate_bootstrap(
    returns: np.ndarray,
    n_sims: int,
    block_size: int = 1,
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    IID or moving-block bootstrap.

    Accepts 1D portfolio returns or 2D asset returns. For 2D input, rows are
    sampled together so cross-asset dependence is preserved inside each block.
    """
    arr, was_1d = _as_2d(returns)
    n_obs, n_assets = arr.shape
    h = _horizon(arr, horizon)
    if n_sims <= 0:
        raise ValueError("n_sims must be positive")
    if block_size < 1 or block_size > n_obs:
        raise ValueError("block_size must be between 1 and the number of observations")

    gen = make_rng(seed, rng)
    sims = np.zeros((n_sims, h, n_assets), dtype=float)
    if block_size == 1:
        idx = gen.integers(0, n_obs, size=(n_sims, h))
        sims = arr[idx]
        return _restore_dim(sims, was_1d)

    n_blocks = int(np.ceil(h / block_size))
    max_start = n_obs - block_size + 1
    for s in range(n_sims):
        starts = gen.integers(0, max_start, size=n_blocks)
        path = np.vstack([arr[start : start + block_size] for start in starts])
        sims[s] = path[:h]
    return _restore_dim(sims, was_1d)


def simulate_stationary_bootstrap(
    returns: np.ndarray,
    n_sims: int,
    avg_block_size: int = 20,
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Stationary bootstrap with geometrically distributed block lengths."""
    arr, was_1d = _as_2d(returns)
    n_obs, n_assets = arr.shape
    h = _horizon(arr, horizon)
    if avg_block_size < 1:
        raise ValueError("avg_block_size must be positive")

    gen = make_rng(seed, rng)
    restart_prob = 1.0 / avg_block_size
    sims = np.zeros((n_sims, h, n_assets), dtype=float)
    for s in range(n_sims):
        idx = int(gen.integers(0, n_obs))
        for t in range(h):
            sims[s, t] = arr[idx]
            if gen.random() < restart_prob:
                idx = int(gen.integers(0, n_obs))
            else:
                idx = (idx + 1) % n_obs
    return _restore_dim(sims, was_1d)


def simulate_permutation(
    returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Random sampling without replacement, repeated/cropped when horizon differs."""
    arr, was_1d = _as_2d(returns)
    n_obs, n_assets = arr.shape
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)
    sims = np.zeros((n_sims, h, n_assets), dtype=float)
    for s in range(n_sims):
        pieces = []
        while sum(len(p) for p in pieces) < h:
            pieces.append(arr[gen.permutation(n_obs)])
        sims[s] = np.vstack(pieces)[:h]
    return _restore_dim(sims, was_1d)


def simulate_parametric(
    returns: np.ndarray,
    n_sims: int,
    distribution: Literal["normal", "t"] = "normal",
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Univariate parametric simulation for portfolio-return mode."""
    arr = validate_returns(returns)
    if arr.ndim != 1:
        raise ValueError("simulate_parametric expects 1D returns")
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)

    if distribution == "normal":
        mu = float(np.mean(arr))
        sigma = float(np.std(arr, ddof=1))
        if sigma <= 0:
            raise ValueError("normal simulation requires non-zero volatility")
        return gen.normal(loc=mu, scale=sigma, size=(n_sims, h))

    if distribution == "t":
        df, loc, scale = stats.t.fit(arr)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Student-t simulation fitted an invalid scale")
        return stats.t.rvs(df, loc=loc, scale=scale, size=(n_sims, h), random_state=gen)

    raise ValueError(f"Unknown distribution: {distribution}")


def simulate_multivariate_normal(
    returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Multivariate normal asset-return simulation with PSD covariance repair."""
    arr = validate_returns(returns)
    if arr.ndim != 2:
        raise ValueError("simulate_multivariate_normal expects 2D asset returns")
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)
    mu = np.mean(arr, axis=0)
    cov = np.atleast_2d(np.cov(arr, rowvar=False))
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    cov = (vecs * np.clip(vals, 1e-12, None)) @ vecs.T
    return gen.multivariate_normal(mu, cov, size=(n_sims, h))


def simulate_multivariate_t(
    returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    df: float | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Multivariate Student-t simulation using empirical mean/covariance."""
    arr = validate_returns(returns)
    if arr.ndim != 2:
        raise ValueError("simulate_multivariate_t expects 2D asset returns")
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)
    nu = float(df or max(5.0, min(30.0, 6.0 / max(stats.kurtosis(arr, axis=None), 0.2))))
    corr = _nearest_psd_corr(np.corrcoef(arr, rowvar=False))
    z = gen.multivariate_normal(np.zeros(arr.shape[1]), corr, size=(n_sims, h))
    chi = gen.chisquare(nu, size=(n_sims, h, 1))
    std_t = z / np.sqrt(chi / nu)
    mu = np.mean(arr, axis=0)
    scale = np.std(arr, axis=0, ddof=1)
    return mu + std_t * scale


def simulate_gaussian_copula(
    multivariate_returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    copula: Literal["gaussian", "t"] = "gaussian",
    df: float = 6.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Empirical-marginal Gaussian or t-copula asset-return simulation.

    Returns shape ``(n_sims, horizon, n_assets)``.
    """
    arr = validate_returns(multivariate_returns)
    if arr.ndim != 2:
        raise ValueError("copula simulation expects 2D asset returns")
    n_obs, n_assets = arr.shape
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)

    uniforms = np.zeros_like(arr)
    for i in range(n_assets):
        uniforms[:, i] = stats.rankdata(arr[:, i], method="average") / (n_obs + 1)
    normals = stats.norm.ppf(uniforms)
    corr = _nearest_psd_corr(np.corrcoef(normals, rowvar=False))

    if copula == "gaussian":
        sim_norm = gen.multivariate_normal(np.zeros(n_assets), corr, size=(n_sims, h))
        sim_unif = stats.norm.cdf(sim_norm)
    elif copula == "t":
        sim_norm = gen.multivariate_normal(np.zeros(n_assets), corr, size=(n_sims, h))
        chi = gen.chisquare(df, size=(n_sims, h, 1))
        sim_t = sim_norm / np.sqrt(chi / df)
        sim_unif = stats.t.cdf(sim_t, df=df)
    else:
        raise ValueError(f"Unknown copula: {copula}")

    sims = np.zeros((n_sims, h, n_assets), dtype=float)
    sorted_returns = np.sort(arr, axis=0)
    quantile_grid = np.linspace(0, 1, n_obs)
    for i in range(n_assets):
        sims[:, :, i] = np.interp(sim_unif[:, :, i], quantile_grid, sorted_returns[:, i])
    return sims


def simulate_garch(
    returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Per-asset GARCH(1,1) simulation with empirical correlation overlay.

    Uses the ``arch`` package when available. If it is unavailable in the
    current environment, falls back to an EWMA volatility simulator and records
    a calibration warning.
    """
    arr = validate_returns(returns)
    if arr.ndim != 2:
        raise ValueError("simulate_garch expects 2D asset returns")
    _n_obs, n_assets = arr.shape
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)
    diagnostics: dict = {"model": "garch_1_1", "warnings": []}
    corr = _nearest_psd_corr(np.corrcoef(arr, rowvar=False))
    z = gen.multivariate_normal(np.zeros(n_assets), corr, size=(n_sims, h))
    sims = np.zeros((n_sims, h, n_assets), dtype=float)

    try:
        from arch import arch_model
    except Exception:
        diagnostics["model"] = "ewma_fallback"
        diagnostics["warnings"].append("arch package unavailable; used EWMA volatility fallback")
        lam = 0.94
        for i in range(n_assets):
            mu = float(np.mean(arr[:, i]))
            var = float(np.var(arr[:, i], ddof=1))
            for s in range(n_sims):
                vt = var
                for t in range(h):
                    sims[s, t, i] = mu + np.sqrt(max(vt, 1e-12)) * z[s, t, i]
                    vt = lam * vt + (1 - lam) * sims[s, t, i] ** 2
        return sims, diagnostics

    for i in range(n_assets):
        series = arr[:, i] * 100
        try:
            fit = arch_model(
                series,
                mean="Constant",
                vol="GARCH",
                p=1,
                q=1,
                dist="t",
            ).fit(disp="off")
            params = fit.params
            mu = float(params.get("mu", np.mean(series))) / 100
            omega = float(params.get("omega", 0.0)) / 10_000
            alpha = float(params.get("alpha[1]", 0.05))
            beta = float(params.get("beta[1]", 0.9))
            persistence = min(max(alpha + beta, 0.0), 0.999)
            unconditional = omega / max(1 - persistence, 1e-6)
            cond_vol = np.asarray(fit.conditional_volatility, dtype=float)
            vt0 = float(cond_vol[-1] / 100) ** 2
            diagnostics[f"asset_{i}"] = {
                "omega": omega,
                "alpha": alpha,
                "beta": beta,
                "persistence": persistence,
            }
        except Exception as exc:
            diagnostics["warnings"].append(
                f"GARCH fit failed for asset {i}: {exc}; used EWMA fallback"
            )
            mu = float(np.mean(arr[:, i]))
            omega = 0.0
            alpha = 0.06
            beta = 0.92
            unconditional = float(np.var(arr[:, i], ddof=1))
            vt0 = unconditional

        for s in range(n_sims):
            vt = max(vt0, unconditional, 1e-12)
            eps_prev = 0.0
            for t in range(h):
                vt = max(omega + alpha * eps_prev**2 + beta * vt, 1e-12)
                eps = np.sqrt(vt) * z[s, t, i]
                sims[s, t, i] = mu + eps
                eps_prev = eps
    return sims, diagnostics


def simulate_heston_scenario(
    returns: np.ndarray,
    n_sims: int,
    horizon: int | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Heston-style stochastic-volatility scenario generator for daily returns.

    This is intentionally labelled as a scenario generator rather than the
    default statistical model because daily multi-asset Heston calibration is
    highly assumption-sensitive.
    """
    arr = validate_returns(returns)
    if arr.ndim != 2:
        raise ValueError("simulate_heston_scenario expects 2D asset returns")
    h = _horizon(arr, horizon)
    gen = make_rng(seed, rng)
    n_obs, n_assets = arr.shape
    mu = np.mean(arr, axis=0)
    theta = np.maximum(np.var(arr, axis=0, ddof=1), 1e-10)
    corr = _nearest_psd_corr(np.corrcoef(arr, rowvar=False))
    z_price = gen.multivariate_normal(np.zeros(n_assets), corr, size=(n_sims, h))
    z_var_raw = gen.normal(size=(n_sims, h, n_assets))

    sims = np.zeros((n_sims, h, n_assets), dtype=float)
    diagnostics = {
        "model": "heston_scenario",
        "warnings": ["Heston output is scenario/model-risk, not default VaR"],
    }
    for i in range(n_assets):
        r = arr[:, i]
        rolling_var = np.square(r - np.mean(r))
        vol_of_vol = float(np.std(np.diff(rolling_var), ddof=1)) if n_obs > 2 else theta[i] * 0.5
        sigma_v = max(vol_of_vol / max(np.sqrt(theta[i]), 1e-6), theta[i] ** 0.5)
        kappa = 1.5
        rho = -0.5
        if n_obs > 3 and np.std(rolling_var[1:], ddof=1) > 0 and np.std(r[1:], ddof=1) > 0:
            rho = float(np.clip(np.corrcoef(r[1:], np.diff(rolling_var))[0, 1], -0.9, 0.9))
        v = np.full(n_sims, theta[i])
        for t in range(h):
            zv = rho * z_price[:, t, i] + np.sqrt(max(1 - rho**2, 1e-8)) * z_var_raw[:, t, i]
            variance_drift = kappa * (theta[i] - v)
            variance_shock = sigma_v * np.sqrt(np.maximum(v, 1e-12)) * zv
            v = np.maximum(v + variance_drift + variance_shock, 1e-12)
            sims[:, t, i] = mu[i] + np.sqrt(v) * z_price[:, t, i]
        diagnostics[f"asset_{i}"] = {
            "theta": float(theta[i]),
            "kappa": kappa,
            "sigma_v": float(sigma_v),
            "rho": float(rho),
        }
    return sims, diagnostics


def evaluate_paths(sims: np.ndarray, initial_capital: float = 100_000.0) -> dict:
    """
    Evaluate multiple return paths.

    ``sims`` must be ``(n_sims, horizon)`` portfolio returns.
    """
    arr = np.asarray(sims, dtype=float)
    if arr.ndim != 2:
        raise ValueError("evaluate_paths expects a 2D simulation array")
    if arr.shape[1] < 2:
        raise ValueError("evaluate_paths requires at least two periods per path")
    if not np.all(np.isfinite(arr)):
        raise ValueError("simulation paths contain NaN or infinite values")
    if np.any(arr <= -1.0):
        raise ValueError("simulation paths contain returns <= -100%")
    equity_paths = initial_capital * np.cumprod(1 + arr, axis=1)
    terminal_wealth = equity_paths[:, -1]
    peaks = np.maximum.accumulate(equity_paths, axis=1)
    drawdowns = (equity_paths - peaks) / peaks
    max_drawdowns = np.min(drawdowns, axis=1)
    tail_cutoff = np.percentile(terminal_wealth, 5)
    terminal_tail = terminal_wealth[terminal_wealth <= tail_cutoff]

    return {
        "median_terminal_wealth": float(np.median(terminal_wealth)),
        "mean_terminal_wealth": float(np.mean(terminal_wealth)),
        "percentile_1_terminal_wealth": float(np.percentile(terminal_wealth, 1)),
        "percentile_5_terminal_wealth": float(np.percentile(terminal_wealth, 5)),
        "percentile_95_terminal_wealth": float(np.percentile(terminal_wealth, 95)),
        "expected_shortfall_terminal_wealth": (
            float(np.mean(terminal_tail)) if len(terminal_tail) else float(tail_cutoff)
        ),
        "prob_loss": float(np.mean(terminal_wealth < initial_capital)),
        "median_max_drawdown": float(np.median(max_drawdowns)),
        "percentile_1_max_drawdown": float(np.percentile(max_drawdowns, 1)),
        "percentile_5_max_drawdown": float(np.percentile(max_drawdowns, 5)),
        "prob_drawdown_10": float(np.mean(max_drawdowns <= -0.10)),
        "prob_drawdown_20": float(np.mean(max_drawdowns <= -0.20)),
        "prob_drawdown_30": float(np.mean(max_drawdowns <= -0.30)),
        "equity_paths": equity_paths,
    }
