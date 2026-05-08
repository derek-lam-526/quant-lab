"""Path-dependent portfolio risk simulation engine."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.models import (
    AllocationModel,
    EqualWeightModel,
    FixedWeightModel,
    InverseVolatilityModel,
    MinVarianceModel,
    MomentumModel,
    RiskParityModel,
    TrendFilterModel,
    VolatilityTargetModel,
)
from quantlab.portfolio_lab.pipeline import RegimeAwareModel
from quantlab.portfolio_lab.regime import RegimeDetector
from quantlab.portfolio_lab.run_manager import resolve_run_path
from quantlab.risk_lab.monte_carlo import (
    evaluate_paths,
    make_rng,
    simulate_bootstrap,
    simulate_garch,
    simulate_gaussian_copula,
    simulate_heston_scenario,
    simulate_multivariate_normal,
    simulate_multivariate_t,
    simulate_parametric,
    simulate_permutation,
    simulate_stationary_bootstrap,
    validate_returns,
)
from quantlab.risk_lab.regime_sim import calibrate_two_state_regimes, simulate_regime_switching
from quantlab.risk_lab.registry import SUPPORTED_RISK_METHODS

RiskMode = Literal["auto", "replay", "returns"]
SUPPORTED_RISK_METHOD_NAMES = tuple(SUPPORTED_RISK_METHODS)


@dataclass
class RiskSimulationConfig:
    run_id: str
    method: str = "stationary_bootstrap"
    mode: RiskMode = "auto"
    n_sims: int = 1_000
    seed: int | None = None
    block_size: int = 20
    sample_paths: int = 20
    output_dir: Path | None = None
    progress_callback: Callable[[int, int], None] | None = None


@dataclass
class RiskSimulationResult:
    run_path: Path
    output_dir: Path
    mode: Literal["replay", "returns"]
    method: str
    summary: dict
    metrics: pl.DataFrame
    calibration: dict
    artifacts: dict[str, Path]


def run_risk_simulation(config: RiskSimulationConfig) -> RiskSimulationResult:
    """Run a risk simulation and persist standard artifacts."""
    if config.n_sims <= 0:
        raise ValueError("n_sims must be positive")
    if config.sample_paths < 0:
        raise ValueError("sample_paths cannot be negative")

    run_path = _resolve_run_path(config.run_id)
    metadata = _load_metadata(run_path)
    replay_error: str | None = None

    if config.mode in ("auto", "replay"):
        try:
            return _run_replay_simulation(config, run_path, metadata)
        except Exception as exc:
            replay_error = str(exc)
            if config.mode == "replay":
                raise

    result = _run_return_level_simulation(config, run_path, metadata, replay_error)
    return result


def _resolve_run_path(run_id: str) -> Path:
    direct = Path(run_id)
    if direct.exists() and direct.is_dir() and (direct / "returns.parquet").exists():
        return direct
    return resolve_run_path(run_id)


def _load_metadata(run_path: Path) -> dict:
    path = run_path / "metadata.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def _quiet_replay_backtest_logs() -> Iterator[None]:
    backtest_logger = logging.getLogger("quantlab.portfolio_lab.backtest")
    previous_level = backtest_logger.level
    backtest_logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        backtest_logger.setLevel(previous_level)


def _load_price_matrix(run_path: Path, metadata: dict) -> pl.DataFrame:
    artifact = metadata.get("artifacts", {}).get("price_matrix", "price_matrix.parquet")
    path = run_path / artifact
    if path.exists():
        return pl.read_parquet(path)
    raise FileNotFoundError("price_matrix.parquet is missing; cannot run full replay")


def _backtest_config_from_metadata(metadata: dict) -> BacktestConfig:
    raw = metadata.get("config")
    if not raw:
        raise ValueError("run metadata is missing BacktestConfig")
    allowed = {f.name for f in fields(BacktestConfig)}
    clean = {k: v for k, v in raw.items() if k in allowed}
    return BacktestConfig(**clean)


def _model_from_metadata(metadata: dict, cfg: BacktestConfig) -> AllocationModel:
    model = metadata.get("model", {})
    name = model.get("name")
    params = model.get("params", {}) or {}
    lookback = int(params.get("lookback", cfg.allocation_lookback))
    benchmark = str(params.get("benchmark", cfg.benchmark))

    if name == "equal_weight":
        return EqualWeightModel()
    if name == "fixed_weight":
        weights = params.get("weights")
        if not weights:
            raise ValueError("fixed_weight replay requires saved model weights")
        return FixedWeightModel({str(k): float(v) for k, v in weights.items()})
    if name in ("inverse_volatility", "inverse_vol"):
        return InverseVolatilityModel(
            lookback=lookback,
            volatility_estimator=str(params.get("volatility_estimator", "standard")),
        )
    if name == "min_variance":
        return MinVarianceModel(
            lookback=lookback,
            max_weight=float(params.get("max_weight", 0.5)),
            min_weight=float(params.get("min_weight", 0.0)),
            covariance_method=str(params.get("covariance_method", "shrinkage")),
            shrinkage=float(params.get("shrinkage", 0.10)),
            ewma_lambda=float(params.get("ewma_lambda", 0.94)),
            l2_reg=float(params.get("l2_reg", 1e-6)),
        )
    if name == "risk_parity":
        return RiskParityModel(
            lookback=lookback,
            covariance_method=str(params.get("covariance_method", "shrinkage")),
            shrinkage=float(params.get("shrinkage", 0.10)),
            ewma_lambda=float(params.get("ewma_lambda", 0.94)),
        )
    if name == "momentum":
        return MomentumModel(
            lookback=lookback,
            top_k=params.get("top_k"),
            equal_weight_winners=bool(params.get("equal_weight_winners", True)),
        )
    if name == "momentum_trend":
        core_params = params.get("core_model", {}).get("params", {})
        core = MomentumModel(
            lookback=int(core_params.get("lookback", cfg.allocation_lookback)),
            top_k=core_params.get("top_k"),
            equal_weight_winners=bool(core_params.get("equal_weight_winners", True)),
        )
        return TrendFilterModel(
            core,
            lookback=int(params.get("lookback", 200)),
            move_to_cash=bool(params.get("move_to_cash", True)),
        )
    if name == "risk_parity_voltarget":
        core = RiskParityModel(lookback=cfg.allocation_lookback)
        return VolatilityTargetModel(
            core,
            target_vol_annual=float(params.get("target_vol", 0.10)),
            lookback=int(params.get("lookback", 20)),
            max_leverage=float(params.get("max_leverage", 1.5)),
        )
    if name == "regime_aware":
        models = {
            "bull_quiet": MomentumModel(lookback=cfg.allocation_lookback),
            "bull_volatile": RiskParityModel(lookback=cfg.allocation_lookback),
            "bear_quiet": MinVarianceModel(lookback=cfg.allocation_lookback),
            "bear_volatile": InverseVolatilityModel(lookback=cfg.allocation_lookback),
            "normal": EqualWeightModel(),
        }
        return RegimeAwareModel(models, RegimeDetector(benchmark=benchmark), default_model="normal")

    raise ValueError(f"Replay does not yet support model '{name}'")


def _price_cols(price_matrix: pl.DataFrame) -> list[str]:
    return [c for c in price_matrix.columns if c != "timestamp"]


def _returns_from_prices(price_matrix: pl.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = _price_cols(price_matrix)
    arr = price_matrix.select(cols).to_numpy().astype(float)
    if np.any(~np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError("price matrix contains invalid or non-positive prices")
    returns = np.diff(arr, axis=0) / arr[:-1]
    validate_returns(returns)
    return returns, cols


def _prices_from_returns(
    returns: np.ndarray,
    initial_prices: np.ndarray,
    timestamps: list,
    cols: list[str],
) -> pl.DataFrame:
    bounded_returns = np.clip(returns, -0.999, None)
    price_arr = np.vstack([
        initial_prices,
        initial_prices * np.cumprod(1 + bounded_returns, axis=0),
    ])
    return pl.DataFrame({"timestamp": timestamps[: len(price_arr)]} | {
        col: price_arr[:, i].tolist() for i, col in enumerate(cols)
    })


def _generate_asset_return_paths(
    method: str,
    returns: np.ndarray,
    benchmark_returns: np.ndarray | None,
    n_sims: int,
    horizon: int,
    block_size: int,
    seed: int | None,
) -> tuple[np.ndarray, dict]:
    diagnostics: dict = {"method": method, "warnings": []}
    rng = make_rng(seed)
    if method == "bootstrap":
        sims = simulate_bootstrap(returns, n_sims, block_size=1, horizon=horizon, rng=rng)
        return sims, diagnostics
    if method == "block_bootstrap":
        sims = simulate_bootstrap(
            returns,
            n_sims,
            block_size=block_size,
            horizon=horizon,
            rng=rng,
        )
        return sims, diagnostics
    if method == "stationary_bootstrap":
        sims = simulate_stationary_bootstrap(
            returns,
            n_sims,
            avg_block_size=block_size,
            horizon=horizon,
            rng=rng,
        )
        return sims, diagnostics
    if method == "permutation":
        return simulate_permutation(returns, n_sims, horizon=horizon, rng=rng), diagnostics
    if method == "normal":
        return simulate_multivariate_normal(returns, n_sims, horizon=horizon, rng=rng), diagnostics
    if method == "t":
        return simulate_multivariate_t(returns, n_sims, horizon=horizon, rng=rng), diagnostics
    if method == "gaussian_copula":
        sims = simulate_gaussian_copula(
            returns,
            n_sims,
            horizon=horizon,
            copula="gaussian",
            rng=rng,
        )
        return sims, diagnostics
    if method == "t_copula":
        sims = simulate_gaussian_copula(
            returns,
            n_sims,
            horizon=horizon,
            copula="t",
            rng=rng,
        )
        return sims, diagnostics
    if method == "garch":
        return simulate_garch(returns, n_sims, horizon=horizon, rng=rng)
    if method == "heston":
        return simulate_heston_scenario(returns, n_sims, horizon=horizon, rng=rng)
    if method == "regime":
        if benchmark_returns is None:
            raise ValueError("regime simulation requires benchmark returns")
        return _simulate_multivariate_regime(returns, benchmark_returns, n_sims, horizon, rng)
    raise ValueError(f"Unknown risk simulation method: {method}")


def _simulate_multivariate_regime(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    n_sims: int,
    horizon: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict]:
    proxy_returns = np.mean(returns, axis=1)
    cal = calibrate_two_state_regimes(proxy_returns, benchmark_returns)
    b = validate_returns(benchmark_returns)
    bench_prices = np.cumprod(1 + b)
    if len(b) < 200:
        states = np.where(b >= np.median(b), 0, 1)
    else:
        states = np.zeros(len(b), dtype=int)
        for i in range(len(b)):
            above_trend = i < 199 or bench_prices[i] >= np.mean(bench_prices[i - 199 : i + 1])
            states[i] = 0 if above_trend else 1
    buckets = [returns[states == 0], returns[states == 1]]
    if len(buckets[1]) < 2:
        buckets[1] = returns
    sims = np.zeros((n_sims, horizon, returns.shape[1]), dtype=float)
    for s in range(n_sims):
        state = int(rng.choice([0, 1], p=cal.initial_probabilities))
        for t in range(horizon):
            bucket = buckets[state]
            sims[s, t] = bucket[int(rng.integers(0, len(bucket)))]
            state = int(rng.choice([0, 1], p=cal.transition_matrix[state]))
    return sims, cal.to_dict()


def _run_replay_simulation(
    config: RiskSimulationConfig,
    run_path: Path,
    metadata: dict,
) -> RiskSimulationResult:
    if not metadata:
        raise ValueError("legacy run has no metadata")
    price_matrix = _load_price_matrix(run_path, metadata)
    cfg = _backtest_config_from_metadata(metadata)
    returns, cols = _returns_from_prices(price_matrix)
    timestamps = price_matrix["timestamp"].to_list()
    horizon = len(timestamps) - 1
    benchmark_col = cfg.benchmark if cfg.benchmark in cols else None
    benchmark_returns = returns[:, cols.index(benchmark_col)] if benchmark_col else None
    simulated_returns, calibration = _generate_asset_return_paths(
        method=config.method,
        returns=returns,
        benchmark_returns=benchmark_returns,
        n_sims=config.n_sims,
        horizon=horizon,
        block_size=config.block_size,
        seed=config.seed,
    )

    base_prices = price_matrix.select(cols).row(0)
    rows: list[dict] = []
    path_rows: list[dict] = []
    replay_cfg = replace(
        cfg,
        start_date=str(timestamps[0])[:10],
        end_date=None,
        name=f"{cfg.name}_risk_replay",
    )
    for sim_id in range(config.n_sims):
        sim_prices = _prices_from_returns(
            simulated_returns[sim_id],
            np.asarray(base_prices, dtype=float),
            timestamps,
            cols,
        )
        model = _model_from_metadata(metadata, cfg)
        with _quiet_replay_backtest_logs():
            result = PortfolioBacktester(sim_prices).run(replay_cfg, model)
        equity = result.equity_curve["portfolio_value"].to_numpy()
        m = result.metrics
        rows.append({
            "simulation": sim_id,
            "terminal_wealth": float(equity[-1]),
            "total_return_pct": float(m.get("total_return_pct", 0.0)),
            "cagr_pct": float(m.get("cagr_pct", 0.0)),
            "annualised_vol_pct": float(m.get("annualised_vol_pct", 0.0)),
            "sharpe": float(m.get("sharpe", 0.0)),
            "max_drawdown_pct": float(m.get("max_drawdown_pct", 0.0)),
            "var_95_pct": float(m.get("var_95_pct", 0.0)),
            "cvar_95_pct": float(m.get("cvar_95_pct", 0.0)),
            "total_turnover_pct": float(m.get("total_turnover_pct", 0.0)),
            "rebalance_cost_pct": float(m.get("rebalance_cost_pct", 0.0)),
            "executed_rebalance_count": int(m.get("executed_rebalance_count", 0)),
        })
        if sim_id < config.sample_paths:
            for rec in result.equity_curve.iter_rows(named=True):
                path_rows.append({
                    "simulation": sim_id,
                    "timestamp": rec["timestamp"],
                    "portfolio_value": rec["portfolio_value"],
                    "benchmark_value": rec["benchmark_value"],
                })
        if config.progress_callback is not None:
            config.progress_callback(sim_id + 1, config.n_sims)

    metrics = pl.DataFrame(rows)
    paths = pl.DataFrame(path_rows) if path_rows else pl.DataFrame()
    calibration = {
        **calibration,
        "mode": "replay",
        "method": config.method,
        "seed": config.seed,
        "n_assets": len(cols),
        "history_observations": int(len(returns)),
        "model": metadata.get("model", {}),
        "warnings": calibration.get("warnings", []),
    }
    summary = _summarize_metrics(metrics, cfg.initial_capital, mode="replay", method=config.method)
    return _save_result(run_path, config, "replay", metrics, paths, summary, calibration)


def _run_return_level_simulation(
    config: RiskSimulationConfig,
    run_path: Path,
    metadata: dict,
    replay_error: str | None,
) -> RiskSimulationResult:
    ret_path = run_path / "returns.parquet"
    if not ret_path.exists():
        raise FileNotFoundError("returns.parquet is missing; cannot run return-level risk")
    returns_df = pl.read_parquet(ret_path)
    hist_returns = validate_returns(returns_df["daily_return"].drop_nulls().to_numpy())
    benchmark_returns = (
        returns_df["benchmark_return"].drop_nulls().to_numpy()
        if "benchmark_return" in returns_df.columns
        else None
    )
    rng = make_rng(config.seed)
    h = len(hist_returns)
    diagnostics: dict = {
        "mode": "returns",
        "method": config.method,
        "seed": config.seed,
        "warnings": [],
    }
    if replay_error:
        diagnostics["warnings"].append(
            f"Full replay unavailable; used return-level fallback: {replay_error}"
        )

    method = config.method
    if method == "bootstrap":
        sims = simulate_bootstrap(hist_returns, config.n_sims, block_size=1, horizon=h, rng=rng)
    elif method == "block_bootstrap":
        sims = simulate_bootstrap(
            hist_returns,
            config.n_sims,
            block_size=config.block_size,
            horizon=h,
            rng=rng,
        )
    elif method == "stationary_bootstrap":
        sims = simulate_stationary_bootstrap(
            hist_returns,
            config.n_sims,
            avg_block_size=config.block_size,
            horizon=h,
            rng=rng,
        )
    elif method == "permutation":
        sims = simulate_permutation(hist_returns, config.n_sims, horizon=h, rng=rng)
    elif method in ("normal", "t"):
        sims = simulate_parametric(
            hist_returns,
            config.n_sims,
            distribution=method,
            horizon=h,
            rng=rng,
        )
    elif method == "regime":
        if benchmark_returns is None:
            raise ValueError("regime return-level simulation requires benchmark_return")
        cal = calibrate_two_state_regimes(hist_returns, benchmark_returns)
        sims = simulate_regime_switching(
            cal.regime_returns["bull"],
            cal.regime_returns["bear"],
            config.n_sims,
            h,
            transition_matrix=cal.transition_matrix,
            initial_probabilities=cal.initial_probabilities,
            rng=rng,
        )
        diagnostics.update(cal.to_dict())
    elif method == "garch":
        asset_sims, diag = simulate_garch(
            hist_returns.reshape(-1, 1),
            config.n_sims,
            horizon=h,
            rng=rng,
        )
        sims = asset_sims[:, :, 0]
        diagnostics.update(diag)
    elif method == "heston":
        asset_sims, diag = simulate_heston_scenario(
            hist_returns.reshape(-1, 1),
            config.n_sims,
            horizon=h,
            rng=rng,
        )
        sims = asset_sims[:, :, 0]
        diagnostics.update(diag)
    else:
        raise ValueError(f"Unknown return-level simulation method: {method}")

    initial_capital = float(metadata.get("config", {}).get("initial_capital", 100_000.0))
    evaluated = evaluate_paths(sims, initial_capital=initial_capital)
    equity_paths = evaluated["equity_paths"]
    metrics = _metrics_from_return_paths(sims, equity_paths, initial_capital)
    timestamps = returns_df["timestamp"].to_list()
    path_rows = []
    for sim_id in range(min(config.sample_paths, len(equity_paths))):
        for t, value in enumerate(equity_paths[sim_id]):
            ts = timestamps[t] if t < len(timestamps) else None
            path_rows.append({
                "simulation": sim_id,
                "timestamp": ts,
                "portfolio_value": float(value),
            })
    paths = pl.DataFrame(path_rows) if path_rows else pl.DataFrame()
    summary = _summarize_metrics(metrics, initial_capital, mode="returns", method=method)
    return _save_result(run_path, config, "returns", metrics, paths, summary, diagnostics)


def _metrics_from_return_paths(
    sims: np.ndarray,
    equity_paths: np.ndarray,
    initial_capital: float,
) -> pl.DataFrame:
    rows = []
    for sim_id, (ret, equity) in enumerate(zip(sims, equity_paths)):
        peaks = np.maximum.accumulate(equity)
        dd = (equity - peaks) / peaks
        var = float(np.percentile(ret, 5))
        tail = ret[ret <= var]
        ret_std = np.std(ret, ddof=1)
        sharpe = float(np.mean(ret) / ret_std * np.sqrt(252)) if ret_std > 0 else 0.0
        terminal_ratio = equity[-1] / initial_capital if initial_capital > 0 else 0.0
        cagr = (terminal_ratio ** (252 / len(ret)) - 1) * 100 if terminal_ratio > 0 else -100.0
        rows.append({
            "simulation": sim_id,
            "terminal_wealth": float(equity[-1]),
            "total_return_pct": float((equity[-1] / initial_capital - 1) * 100),
            "cagr_pct": float(cagr),
            "annualised_vol_pct": float(np.std(ret, ddof=1) * np.sqrt(252) * 100),
            "sharpe": sharpe,
            "max_drawdown_pct": float(np.min(dd) * 100),
            "var_95_pct": var * 100,
            "cvar_95_pct": float(np.mean(tail) * 100) if len(tail) else var * 100,
            "total_turnover_pct": 0.0,
            "rebalance_cost_pct": 0.0,
            "executed_rebalance_count": 0,
        })
    return pl.DataFrame(rows)


def _summarize_metrics(
    metrics: pl.DataFrame,
    initial_capital: float,
    mode: str,
    method: str,
) -> dict:
    terminal = metrics["terminal_wealth"].to_numpy()
    max_dd = metrics["max_drawdown_pct"].to_numpy()
    tail_cutoff = np.percentile(terminal, 5)
    tail = terminal[terminal <= tail_cutoff]
    summary = {
        "mode": mode,
        "method": method,
        "simulations": len(metrics),
        "initial_wealth": float(initial_capital),
        "median_terminal_wealth": float(np.median(terminal)),
        "mean_terminal_wealth": float(np.mean(terminal)),
        "percentile_1_terminal_wealth": float(np.percentile(terminal, 1)),
        "percentile_5_terminal_wealth": float(np.percentile(terminal, 5)),
        "percentile_95_terminal_wealth": float(np.percentile(terminal, 95)),
        "expected_shortfall_terminal_wealth": (
            float(np.mean(tail)) if len(tail) else float(tail_cutoff)
        ),
        "prob_loss": float(np.mean(terminal < initial_capital)),
        "median_max_drawdown_pct": float(np.median(max_dd)),
        "percentile_1_max_drawdown_pct": float(np.percentile(max_dd, 1)),
        "percentile_5_max_drawdown_pct": float(np.percentile(max_dd, 5)),
        "prob_drawdown_10": float(np.mean(max_dd <= -10)),
        "prob_drawdown_20": float(np.mean(max_dd <= -20)),
        "prob_drawdown_30": float(np.mean(max_dd <= -30)),
        "median_cvar_95_pct": float(np.median(metrics["cvar_95_pct"].to_numpy())),
        "median_turnover_pct": float(np.median(metrics["total_turnover_pct"].to_numpy())),
        "median_rebalance_cost_pct": float(np.median(metrics["rebalance_cost_pct"].to_numpy())),
    }
    return summary


def _save_result(
    run_path: Path,
    config: RiskSimulationConfig,
    mode: Literal["replay", "returns"],
    metrics: pl.DataFrame,
    paths: pl.DataFrame,
    summary: dict,
    calibration: dict,
) -> RiskSimulationResult:
    stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    out = config.output_dir or (run_path / "risk" / f"{stamp}_{config.method}_{mode}")
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "risk_summary.json"
    calibration_path = out / "risk_calibration.json"
    metrics_path = out / "risk_metrics.parquet"
    paths_path = out / "risk_paths_sample.parquet"

    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    calibration_path.write_text(json.dumps(calibration, indent=2, default=str), encoding="utf-8")
    metrics.write_parquet(metrics_path)
    if not paths.is_empty():
        paths.write_parquet(paths_path)

    artifacts = {
        "summary": summary_path,
        "calibration": calibration_path,
        "metrics": metrics_path,
    }
    if paths_path.exists():
        artifacts["paths_sample"] = paths_path
    return RiskSimulationResult(
        run_path=run_path,
        output_dir=out,
        mode=mode,
        method=config.method,
        summary=summary,
        metrics=metrics,
        calibration=calibration,
        artifacts=artifacts,
    )
