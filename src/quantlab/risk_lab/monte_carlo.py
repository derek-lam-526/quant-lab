"""
Monte Carlo Simulation Lab.
Generates synthetic return paths for stress testing and probability analysis.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import polars as pl
from scipy import stats

logger = logging.getLogger(__name__)


def simulate_bootstrap(returns: np.ndarray, n_sims: int, block_size: int = 1) -> np.ndarray:
    """
    Random sampling with replacement (Bootstrap).
    If block_size > 1, uses block bootstrap to preserve autocorrelation.
    Returns: (n_sims, T)
    """
    T = len(returns)
    if block_size == 1:
        return np.random.choice(returns, size=(n_sims, T), replace=True)
    
    # Block bootstrap
    sims = np.zeros((n_sims, T))
    n_blocks = int(np.ceil(T / block_size))
    
    for i in range(n_sims):
        # Pick random starting indices for blocks
        start_idx = np.random.randint(0, T - block_size + 1, size=n_blocks)
        path = []
        for idx in start_idx:
            path.extend(returns[idx : idx + block_size])
        sims[i, :] = path[:T]
        
    return sims


def simulate_permutation(returns: np.ndarray, n_sims: int) -> np.ndarray:
    """
    Random sampling without replacement (Permutation).
    Generates reshuffled paths of the exact historical returns.
    Returns: (n_sims, T)
    """
    T = len(returns)
    sims = np.zeros((n_sims, T))
    for i in range(n_sims):
        sims[i, :] = np.random.permutation(returns)
    return sims


def simulate_parametric(returns: np.ndarray, n_sims: int, distribution: Literal["normal", "t"] = "normal") -> np.ndarray:
    """
    Parametric simulation (e.g. GBM/Normal or Student's t).
    Fits the historical distribution and generates random paths.
    Returns: (n_sims, T)
    """
    T = len(returns)
    
    if distribution == "normal":
        mu = np.mean(returns)
        sigma = np.std(returns, ddof=1)
        return np.random.normal(loc=mu, scale=sigma, size=(n_sims, T))
        
    elif distribution == "t":
        df, loc, scale = stats.t.fit(returns)
        return stats.t.rvs(df, loc=loc, scale=scale, size=(n_sims, T))
        
    raise ValueError(f"Unknown distribution: {distribution}")


def simulate_gaussian_copula(multivariate_returns: np.ndarray, n_sims: int) -> np.ndarray:
    """
    Multivariate Gaussian Copula simulation.
    Preserves the correlation structure between assets while mapping exactly
    back to their individual empirical marginal distributions.
    
    multivariate_returns: (T, N) where N is number of assets.
    Returns: (n_sims, T, N)
    """
    T, N = multivariate_returns.shape
    sims = np.zeros((n_sims, T, N))
    
    # 1. Map empirical returns to uniform [0, 1] using rank
    uniforms = np.zeros_like(multivariate_returns)
    for i in range(N):
        # rankdata returns 1-based ranks. Divide by T+1 to avoid 1.0 (inf in normal ppf)
        uniforms[:, i] = stats.rankdata(multivariate_returns[:, i]) / (T + 1)
        
    # 2. Map uniform to standard normal
    normals = stats.norm.ppf(uniforms)
    
    # 3. Calculate correlation matrix of the normals
    # Add small ridge to diagonal to ensure positive semi-definite
    corr = np.corrcoef(normals, rowvar=False) + np.eye(N) * 1e-8
    
    # Generate sims
    for s in range(n_sims):
        # Generate multivariate normal
        sim_norm = np.random.multivariate_normal(np.zeros(N), corr, size=T)
        
        # Map back to uniform
        sim_unif = stats.norm.cdf(sim_norm)
        
        # Map back to empirical marginals using inverse empirical CDF (percentile)
        for i in range(N):
            sims[s, :, i] = np.percentile(multivariate_returns[:, i], sim_unif[:, i] * 100)
            
    return sims


def evaluate_paths(sims: np.ndarray, initial_capital: float = 100_000.0) -> dict:
    """
    Evaluate multiple Monte Carlo equity paths.
    sims: (n_sims, T) array of returns.
    """
    # Convert returns to equity curves
    equity_paths = initial_capital * np.cumprod(1 + sims, axis=1)
    
    terminal_wealth = equity_paths[:, -1]
    
    # Max Drawdowns
    peaks = np.maximum.accumulate(equity_paths, axis=1)
    drawdowns = (equity_paths - peaks) / peaks
    max_drawdowns = np.min(drawdowns, axis=1)
    
    return {
        "median_terminal_wealth": float(np.median(terminal_wealth)),
        "mean_terminal_wealth": float(np.mean(terminal_wealth)),
        "percentile_5_terminal_wealth": float(np.percentile(terminal_wealth, 5)),
        "percentile_95_terminal_wealth": float(np.percentile(terminal_wealth, 95)),
        "prob_loss": float(np.mean(terminal_wealth < initial_capital)),
        "median_max_drawdown": float(np.median(max_drawdowns)),
        "percentile_5_max_drawdown": float(np.percentile(max_drawdowns, 5)), # worst cases
        "equity_paths": equity_paths, # for plotting
    }
