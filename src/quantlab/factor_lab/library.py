"""ETF-ready factor library built on wide price matrices."""

from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.factor_lab.preprocessing import preprocess_factor_frame, price_columns
from quantlab.factor_lab.schemas import FactorPanel, FactorSpec
from quantlab.indicators import rate_of_change, rolling_volatility, sma


def default_factor_specs(names: list[str] | None = None, lookback: int = 252) -> list[FactorSpec]:
    """Return FactorSpec objects with sensible ETF defaults."""

    selected = names or ["momentum", "low_vol", "trend"]
    out: list[FactorSpec] = []
    for name in selected:
        if name == "momentum":
            out.append(FactorSpec(name=name, lookback=lookback))
        elif name == "low_vol":
            out.append(FactorSpec(name=name, lookback=min(60, lookback), direction="lower"))
        elif name == "trend":
            out.append(FactorSpec(name=name, lookback=max(200, lookback), params={"fast": 50}))
        elif name == "short_reversal":
            out.append(FactorSpec(name=name, lookback=21, direction="lower"))
        elif name == "downside_vol":
            out.append(FactorSpec(name=name, lookback=min(63, lookback), direction="lower"))
        elif name == "drawdown_recovery":
            out.append(FactorSpec(name=name, lookback=min(126, lookback)))
        elif name == "relative_strength":
            out.append(FactorSpec(name=name, lookback=min(126, lookback)))
        elif name == "beta":
            out.append(FactorSpec(name=name, lookback=min(126, lookback), direction="lower"))
        elif name == "correlation":
            out.append(FactorSpec(name=name, lookback=min(126, lookback), direction="lower"))
        elif name == "carry":
            out.append(FactorSpec(name=name, lookback=min(63, lookback)))
        else:
            raise ValueError(f"Unknown factor: {name}")
    return out


def compute_raw_factor(prices: pl.DataFrame, spec: FactorSpec, benchmark: str | None = None) -> pl.DataFrame:
    """Compute an unstandardized factor panel for a spec."""

    cols = price_columns(prices)
    name = spec.name
    lb = spec.lookback

    if name in {"momentum", "relative_strength"}:
        exprs = [rate_of_change(c, lb).alias(c) for c in cols]
        raw = prices.select(["timestamp"] + exprs)
        if name == "relative_strength" and benchmark and benchmark in raw.columns:
            raw = raw.with_columns([(pl.col(c) - pl.col(benchmark)).alias(c) for c in cols])
        return raw

    if name == "short_reversal":
        return prices.select(["timestamp"] + [rate_of_change(c, lb).alias(c) for c in cols])

    if name == "low_vol":
        return prices.select(["timestamp"] + [
            rolling_volatility(c, window=lb, annualise=True).alias(c) for c in cols
        ])

    if name == "trend":
        fast = int(spec.params.get("fast", 50))
        return prices.select(["timestamp"] + [((sma(c, fast) / sma(c, lb)) - 1).alias(c) for c in cols])

    if name == "downside_vol":
        returns = prices.select(["timestamp"] + [pl.col(c).pct_change().alias(c) for c in cols])
        arr = returns.select(cols).to_numpy().astype(float)
        out = np.full_like(arr, np.nan, dtype=float)
        for idx in range(lb - 1, len(arr)):
            window = arr[idx - lb + 1 : idx + 1]
            downside = np.where(window < 0, window, np.nan)
            out[idx] = np.nanstd(downside, axis=0, ddof=1) * np.sqrt(252)
        return pl.concat([prices.select("timestamp"), pl.DataFrame(out, schema=cols, orient="row")], how="horizontal")

    if name == "drawdown_recovery":
        arr = prices.select(cols).to_numpy().astype(float)
        out = np.full_like(arr, np.nan, dtype=float)
        for idx in range(lb - 1, len(arr)):
            window = arr[idx - lb + 1 : idx + 1]
            peak = np.nanmax(window, axis=0)
            trough = np.nanmin(window, axis=0)
            current = arr[idx]
            max_dd = np.where(peak > 0, trough / peak - 1, np.nan)
            current_dd = np.where(peak > 0, current / peak - 1, np.nan)
            out[idx] = current_dd - max_dd
        return pl.concat([prices.select("timestamp"), pl.DataFrame(out, schema=cols, orient="row")], how="horizontal")

    if name in {"beta", "correlation"}:
        if not benchmark or benchmark not in prices.columns:
            raise ValueError(f"Factor '{name}' requires benchmark column in price matrix")
        returns = prices.select(["timestamp"] + [pl.col(c).pct_change().alias(c) for c in cols])
        arr = returns.select(cols).to_numpy().astype(float)
        bench_idx = cols.index(benchmark)
        b = arr[:, bench_idx]
        out = np.full_like(arr, np.nan, dtype=float)
        for idx in range(lb - 1, len(arr)):
            bw = b[idx - lb + 1 : idx + 1]
            var_b = np.nanvar(bw, ddof=1)
            for col_idx in range(len(cols)):
                xw = arr[idx - lb + 1 : idx + 1, col_idx]
                valid = np.isfinite(xw) & np.isfinite(bw)
                if valid.sum() < max(10, lb // 4):
                    continue
                if name == "beta":
                    out[idx, col_idx] = np.cov(xw[valid], bw[valid])[0, 1] / var_b if var_b > 0 else np.nan
                else:
                    sx = np.std(xw[valid], ddof=1)
                    sb = np.std(bw[valid], ddof=1)
                    out[idx, col_idx] = np.corrcoef(xw[valid], bw[valid])[0, 1] if sx > 0 and sb > 0 else np.nan
        return pl.concat([prices.select("timestamp"), pl.DataFrame(out, schema=cols, orient="row")], how="horizontal")

    if name == "carry":
        # ETF carry proxy: lower trailing realized volatility plus positive short horizon drift.
        vol = prices.select([rolling_volatility(c, window=lb, annualise=True).alias(c) for c in cols])
        drift = prices.select([rate_of_change(c, max(21, lb // 3)).alias(c) for c in cols])
        arr = drift.to_numpy().astype(float) - vol.to_numpy().astype(float)
        return pl.concat([prices.select("timestamp"), pl.DataFrame(arr, schema=cols, orient="row")], how="horizontal")

    raise ValueError(f"Unknown factor: {name}")


def compute_factor_panel(
    prices: pl.DataFrame,
    spec: FactorSpec,
    benchmark: str | None = None,
) -> FactorPanel:
    """Compute raw and standardized score panels for one factor."""

    raw = compute_raw_factor(prices, spec, benchmark)
    scores = preprocess_factor_frame(
        raw,
        direction=spec.direction,
        transform=spec.transform,
        winsorize_pct=spec.winsorize_pct,
        zscore_method=spec.zscore_method,
        volatility_scale=bool(spec.params.get("volatility_scale", False)),
        scale_window=int(spec.params.get("scale_window", 60)),
    )
    return FactorPanel(
        spec=spec,
        raw=raw,
        scores=scores,
        metadata={"benchmark": benchmark, "columns": price_columns(scores)},
    )


def compute_factor_panels(
    prices: pl.DataFrame,
    specs: list[FactorSpec],
    benchmark: str | None = None,
) -> dict[str, FactorPanel]:
    """Compute a dictionary of factor panels keyed by factor name."""

    return {spec.name: compute_factor_panel(prices, spec, benchmark) for spec in specs}


def combine_factor_panels(panels: dict[str, FactorPanel], weights: dict[str, float]) -> pl.DataFrame:
    """Combine standardized panels into one composite score matrix."""

    active = [(name, float(weights.get(name, 0.0))) for name in panels if float(weights.get(name, 0.0)) > 0]
    if not active:
        active = [(name, 1.0 / len(panels)) for name in panels]
    total = sum(w for _, w in active)
    active = [(name, w / total) for name, w in active]
    first = panels[active[0][0]].scores
    cols = price_columns(first)
    composite = np.zeros((len(first), len(cols)), dtype=float)
    for name, weight in active:
        arr = panels[name].scores.select(cols).to_numpy().astype(float)
        composite += np.nan_to_num(arr, nan=0.0) * weight
    return pl.concat([first.select("timestamp"), pl.DataFrame(composite, schema=cols, orient="row")], how="horizontal")
