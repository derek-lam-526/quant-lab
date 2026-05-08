"""Robust covariance and volatility estimators for allocation models."""

from __future__ import annotations

import numpy as np


def clean_returns(returns: np.ndarray) -> np.ndarray:
    """Keep only finite return rows."""

    if returns.size == 0:
        return returns
    return returns[np.all(np.isfinite(returns), axis=1)]


def robust_volatility(returns: np.ndarray) -> np.ndarray:
    """MAD-based volatility estimate with standard deviation fallback."""

    r = clean_returns(returns)
    if len(r) < 2:
        return np.zeros(returns.shape[1] if returns.ndim == 2 else 0)
    median = np.nanmedian(r, axis=0)
    mad = np.nanmedian(np.abs(r - median), axis=0)
    robust = 1.4826 * mad
    fallback = np.nanstd(r, axis=0, ddof=1)
    return np.where(robust > 1e-12, robust, fallback)


def estimate_covariance(
    returns: np.ndarray,
    *,
    method: str = "shrinkage",
    shrinkage: float = 0.10,
    ewma_lambda: float = 0.94,
) -> np.ndarray:
    """Estimate a positive semi-definite covariance matrix."""

    r = clean_returns(returns)
    n_assets = returns.shape[1] if returns.ndim == 2 else 0
    if n_assets == 0:
        return np.zeros((0, 0))
    if len(r) < 2:
        return np.eye(n_assets) * 1e-8

    if method == "sample":
        sigma = np.atleast_2d(np.cov(r, rowvar=False)).astype(float)
    elif method == "ewma":
        sigma = _ewma_covariance(r, ewma_lambda)
    elif method == "shrinkage":
        sample = np.atleast_2d(np.cov(r, rowvar=False)).astype(float)
        diag = np.diag(np.diag(sample))
        alpha = min(max(float(shrinkage), 0.0), 1.0)
        sigma = (1.0 - alpha) * sample + alpha * diag
    else:
        raise ValueError("covariance method must be sample, shrinkage, or ewma")

    return repair_covariance(sigma, n_assets)


def repair_covariance(sigma: np.ndarray, n_assets: int) -> np.ndarray:
    """Symmetrize and add jitter when covariance is singular or indefinite."""

    sigma = np.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)
    sigma = np.atleast_2d(sigma).astype(float)
    if sigma.shape != (n_assets, n_assets):
        return np.eye(n_assets) * 1e-8
    sigma = (sigma + sigma.T) / 2.0
    try:
        min_eig = float(np.min(np.linalg.eigvalsh(sigma)))
    except np.linalg.LinAlgError:
        return np.eye(n_assets) * 1e-8
    if not np.isfinite(min_eig):
        return np.eye(n_assets) * 1e-8
    if min_eig < 1e-10:
        sigma = sigma + np.eye(n_assets) * (1e-10 - min_eig)
    return sigma


def _ewma_covariance(returns: np.ndarray, ewma_lambda: float) -> np.ndarray:
    lam = min(max(float(ewma_lambda), 0.0), 0.999)
    demeaned = returns - np.nanmean(returns, axis=0)
    n = len(demeaned)
    weights = np.array([(1.0 - lam) * lam ** (n - 1 - i) for i in range(n)], dtype=float)
    weights = weights / weights.sum()
    return (demeaned * weights[:, None]).T @ demeaned
