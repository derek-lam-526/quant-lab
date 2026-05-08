"""End-to-end alpha experiment orchestration."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from quantlab.alpha_lab.buckets import build_bucket_constituents
from quantlab.alpha_lab.data_check import DataCheckResult, run_data_check
from quantlab.alpha_lab.factors import expand_factor_specs, factor_lineage
from quantlab.alpha_lab.report import generate_alpha_report
from quantlab.alpha_lab.run_manager import create_alpha_run_dir, write_alpha_metadata
from quantlab.alpha_lab.schemas import AlphaExperimentConfig
from quantlab.factor_lab.models import MultiFactorModel
from quantlab.factor_lab.optimizer import optimize_factor_weights
from quantlab.factor_lab.report import generate_factor_report
from quantlab.factor_lab.research import evaluate_composite, run_factor_research
from quantlab.factor_lab.run_manager import save_factor_optimization
from quantlab.factor_lab.schemas import FactorSpec
from quantlab.portfolio_lab.backtest import BacktestConfig, PortfolioBacktester
from quantlab.portfolio_lab.report import generate_portfolio_report
from quantlab.portfolio_lab.run_manager import save_run
from quantlab.qdata.storage import DataStore
from quantlab.qdata.transforms import build_price_matrix
from quantlab.risk_lab.engine import RiskSimulationConfig, run_risk_simulation
from quantlab.risk_lab.report import generate_risk_report


@dataclass
class AlphaExperimentResult:
    """Saved alpha experiment result."""

    path: Path
    summary: pl.DataFrame
    leaderboard: pl.DataFrame
    approval: dict[str, Any]
    artifacts: dict[str, str]


def run_alpha_experiment(
    config: AlphaExperimentConfig,
    *,
    config_path: str | Path | None = None,
    no_report: bool = False,
    output_dir: Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> AlphaExperimentResult:
    """Run the full alpha workflow and persist an experiment dossier."""

    def progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(message)

    progress("Creating alpha run directory")
    run_path = create_alpha_run_dir(config.name, output_dir)
    progress("Checking data readiness")
    data_check = run_data_check(config)
    data_check.rows.write_parquet(run_path / "data_quality.parquet")

    progress("Loading price matrix")
    price_matrix = _load_price_matrix(config, data_check)
    train_prices, holdout_prices = _split_train_holdout(price_matrix, config)
    default_lookback = int(config.backtest.get("lookback", 252))
    progress("Expanding factor grid")
    specs = expand_factor_specs(
        config.factors,
        config.factor_grid,
        preprocessing=config.preprocessing,
        default_lookback=default_lookback,
    )
    (run_path / "factor_lineage.json").write_text(
        json.dumps(factor_lineage(specs), indent=2, default=str),
        encoding="utf-8",
    )

    progress(f"Running factor research for {len(specs)} factor spec(s)")
    research = run_factor_research(
        train_prices,
        specs,
        universe=config.universe,
        horizons=config.horizons,
        benchmark=data_check.resolved_universe.benchmark
        if data_check.resolved_universe.benchmark in train_prices.columns
        else None,
        quantiles=int(
            config.bucket_policy.min_assets if config.bucket_policy.min_assets > 2 else 5
        ),
        cost_bps=float(config.bucket_policy.cost_bps),
    )
    progress("Optimizing factor weights")
    optimization = optimize_factor_weights(
        research.panels,
        train_prices,
        horizons=config.horizons,
        train_window=int(config.walk_forward.get("train_window", 756)),
        test_window=int(config.walk_forward.get("test_window", 252)),
        quantiles=int(
            config.bucket_policy.min_assets if config.bucket_policy.min_assets > 2 else 5
        ),
        cost_bps=float(config.bucket_policy.cost_bps),
    )
    progress("Saving factor artifacts")
    factor_run = save_factor_optimization(research, optimization)
    factor_report = (
        generate_factor_report(factor_run) if not no_report else factor_run / "report.html"
    )

    progress("Building alpha leaderboards")
    lineage = factor_lineage(specs)
    leaderboard = _factor_leaderboard(research, optimization.weights)
    leaderboard.write_parquet(run_path / "leaderboard.parquet")
    combination_leaderboard = _combination_leaderboard(research, optimization.weights, config)
    combination_leaderboard.write_parquet(run_path / "combination_leaderboard.parquet")

    portfolio_specs, portfolio_weights = _portfolio_factor_inputs(
        specs,
        optimization.weights,
        tradable_symbols=data_check.resolved_universe.symbols,
    )
    portfolio_weighting = _portfolio_weighting(config.bucket_policy.method)
    progress(f"Running portfolio backtest with {portfolio_weighting} weighting")
    model = MultiFactorModel(
        factor_weights=portfolio_weights,
        factor_specs=portfolio_specs,
        top_k=max(1, int(config.bucket_policy.top_k)),
        top_quantile=float(config.bucket_policy.top_quantile),
        lookback=default_lookback,
        weighting=portfolio_weighting,
        max_weight=config.bucket_policy.max_weight,
        benchmark=(
            data_check.resolved_universe.benchmark
            if data_check.resolved_universe.benchmark in data_check.resolved_universe.symbols
            else None
        ),
    )
    backtest_result = PortfolioBacktester(price_matrix).run(
        _backtest_config(config, data_check, suffix="alpha"),
        model,
    )
    portfolio_run = save_run(backtest_result)
    portfolio_report = portfolio_run / "report.html"
    if not no_report:
        progress("Generating portfolio report")
        generate_portfolio_report(backtest_result, portfolio_report)

    progress("Writing alpha diagnostics")
    diagnostics = _write_alpha_diagnostics(
        run_path=run_path,
        research=research,
        optimization=optimization,
        data_check=data_check,
        lineage=lineage,
        config=config,
        backtest_result=backtest_result,
    )

    progress("Running forward validation")
    forward_validation = _forward_validation(
        config,
        data_check,
        price_matrix,
        model,
        train_prices,
        holdout_prices,
    )
    (run_path / "forward_validation.json").write_text(
        json.dumps(forward_validation, indent=2, default=str),
        encoding="utf-8",
    )

    risk_artifact = None
    risk_summary: dict[str, Any] = {}
    if bool(config.risk.get("enabled", False)):
        progress(f"Running risk simulation ({config.risk.get('method', 'stationary_bootstrap')})")
        risk_result = run_risk_simulation(
            RiskSimulationConfig(
                run_id=str(portfolio_run),
                method=str(config.risk.get("method", "stationary_bootstrap")),
                mode=str(config.risk.get("mode", "auto")),  # type: ignore[arg-type]
                n_sims=int(config.risk.get("sims", 250)),
                seed=config.risk.get("seed"),
                block_size=int(config.risk.get("block_size", 20)),
                sample_paths=int(config.risk.get("sample_paths", 10)),
            )
        )
        risk_artifact = risk_result.output_dir
        risk_summary = risk_result.summary
        if not no_report:
            progress("Generating risk report")
            generate_risk_report(risk_result)

    progress("Evaluating approval gates")
    summary = _summary_frame(backtest_result.metrics, forward_validation, risk_summary)
    summary.write_parquet(run_path / "summary.parquet")
    (run_path / "summary.csv").write_text(summary.write_csv(), encoding="utf-8")
    approval = _evaluate_approval(
        config, summary.row(0, named=True), forward_validation, risk_summary
    )
    (run_path / "approval.json").write_text(
        json.dumps(approval, indent=2, default=str),
        encoding="utf-8",
    )

    artifacts = {
        "data_quality": str(run_path / "data_quality.parquet"),
        "factor_lineage": str(run_path / "factor_lineage.json"),
        "factor_run": str(factor_run),
        "factor_report": str(factor_report),
        "portfolio_run": str(portfolio_run),
        "portfolio_report": str(portfolio_report),
        "forward_validation": str(run_path / "forward_validation.json"),
        "leaderboard": str(run_path / "leaderboard.parquet"),
        "combination_leaderboard": str(run_path / "combination_leaderboard.parquet"),
        **diagnostics,
    }
    if risk_artifact is not None:
        artifacts["risk_run"] = str(risk_artifact)
    write_alpha_metadata(
        run_path,
        name=config.name,
        config=config.model_dump(mode="json", exclude_none=True),
        artifacts=artifacts,
        config_path=str(config_path) if config_path else None,
    )
    if not no_report:
        progress("Generating alpha report")
        artifacts["alpha_report"] = str(generate_alpha_report(run_path))
        write_alpha_metadata(
            run_path,
            name=config.name,
            config=config.model_dump(mode="json", exclude_none=True),
            artifacts=artifacts,
            config_path=str(config_path) if config_path else None,
        )
    progress("Alpha run complete")
    return AlphaExperimentResult(
        path=run_path,
        summary=summary,
        leaderboard=leaderboard,
        approval=approval,
        artifacts=artifacts,
    )


def _load_price_matrix(config: AlphaExperimentConfig, data_check: DataCheckResult) -> pl.DataFrame:
    symbols = list(
        dict.fromkeys(
            [
                *data_check.resolved_universe.symbols,
                data_check.resolved_universe.benchmark,
            ]
        )
    )
    bars = DataStore().read_bars(layer=config.data_layer, dataset="bars", symbols=symbols)
    if bars.is_empty():
        raise ValueError("No data found for alpha experiment")
    price_col = (
        "adjusted_close" if bars["adjusted_close"].null_count() < len(bars) * 0.5 else "close"
    )
    prices = build_price_matrix(bars, price_col=price_col)
    cols = [symbol for symbol in symbols if symbol in prices.columns]
    prices = (
        prices.select(["timestamp"] + cols)
        .with_columns([pl.col(col).forward_fill() for col in cols])
        .drop_nulls()
    )
    if config.date_range.start:
        prices = prices.filter(
            pl.col("timestamp") >= pl.lit(config.date_range.start).str.to_datetime()
        )
    if config.date_range.end:
        prices = prices.filter(
            pl.col("timestamp") <= pl.lit(config.date_range.end).str.to_datetime()
        )
    return prices


def _split_train_holdout(
    price_matrix: pl.DataFrame,
    config: AlphaExperimentConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if config.holdout_range is None or config.holdout_range.start is None:
        return price_matrix, pl.DataFrame()
    train = price_matrix.filter(
        pl.col("timestamp") < pl.lit(config.holdout_range.start).str.to_datetime()
    )
    holdout = price_matrix.filter(
        pl.col("timestamp") >= pl.lit(config.holdout_range.start).str.to_datetime()
    )
    if config.holdout_range.end:
        holdout = holdout.filter(
            pl.col("timestamp") <= pl.lit(config.holdout_range.end).str.to_datetime()
        )
    if train.height < 30:
        raise ValueError("Holdout split leaves fewer than 30 training rows")
    return train, holdout


def _factor_leaderboard(research: object, weights: dict[str, float]) -> pl.DataFrame:
    rows = []
    for ev in research.evaluations:
        rows.append(
            {
                "factor": ev.factor_name,
                "horizon": ev.horizon,
                "selected_weight": float(weights.get(ev.factor_name, 0.0)),
                **ev.metrics,
            }
        )
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows).sort(["selected_weight", "icir"], descending=[True, True])


def _combination_leaderboard(
    research: object,
    optimized_weights: dict[str, float],
    config: AlphaExperimentConfig,
) -> pl.DataFrame:
    """Evaluate simple composite candidates for the primary forward horizon."""

    factors = list(research.panels)
    if not factors:
        return pl.DataFrame()
    equal_weights = {factor: 1.0 / len(factors) for factor in factors}
    candidates = [("equal_weight", equal_weights), ("optimized", optimized_weights)]
    candidates.extend((f"single_{factor}", {factor: 1.0}) for factor in factors)
    horizon = int(config.horizons[0])
    rows = []
    for name, weights in candidates:
        ev = evaluate_composite(
            research.panels,
            weights,
            research.forward_returns,
            horizon=horizon,
            quantiles=int(
                config.bucket_policy.min_assets if config.bucket_policy.min_assets > 2 else 5
            ),
            cost_bps=float(config.bucket_policy.cost_bps),
        )
        metrics = ev.metrics
        robust_score = (
            float(metrics.get("icir", 0.0))
            + float(metrics.get("cost_adjusted_spread_sharpe", 0.0))
            + float(metrics.get("hit_rate", 0.0))
            - float(metrics.get("turnover", 0.0))
        )
        rows.append(
            {
                "combination": name,
                "horizon": horizon,
                "robust_score": robust_score,
                "weights": json.dumps(weights, sort_keys=True),
                **metrics,
            }
        )
    return pl.DataFrame(rows).sort("robust_score", descending=True)


def _write_alpha_diagnostics(
    *,
    run_path: Path,
    research: object,
    optimization: object,
    data_check: DataCheckResult,
    lineage: list[dict[str, Any]],
    config: AlphaExperimentConfig,
    backtest_result: object,
) -> dict[str, str]:
    """Persist alpha-level diagnostics for post-run investigation."""

    from quantlab.factor_lab.library import combine_factor_panels

    weights = {str(k): float(v) for k, v in optimization.weights.items()}
    factor_scores = {
        str(k): float(v) for k, v in optimization.factor_scores.items()
    }
    component_scores = {
        str(factor): {str(k): float(v) for k, v in components.items()}
        for factor, components in optimization.component_scores.items()
    }
    (run_path / "factor_weights.json").write_text(
        json.dumps(
            {
                "weights": weights,
                "factor_scores": factor_scores,
                "component_scores": component_scores,
                "diagnostics": optimization.diagnostics,
                "fold_weights": optimization.fold_weights,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    lineage_by_factor = {str(row.get("name")): row for row in lineage}
    weight_rows = []
    for factor in sorted(set(research.panels) | set(weights) | set(factor_scores)):
        row = {
            "factor": factor,
            "selected_weight": float(weights.get(factor, 0.0)),
            "robust_score": factor_scores.get(factor),
            **{
                f"component_{name}": value
                for name, value in component_scores.get(factor, {}).items()
            },
        }
        row.update(lineage_by_factor.get(factor, {}))
        weight_rows.append(row)
    factor_weights = pl.DataFrame(weight_rows) if weight_rows else pl.DataFrame()
    if not factor_weights.is_empty():
        factor_weights.write_parquet(run_path / "factor_weights.parquet")

    cols = [
        symbol
        for symbol in data_check.resolved_universe.symbols
        if any(symbol in panel.scores.columns for panel in research.panels.values())
    ]
    factor_score_frames = []
    for factor, panel in research.panels.items():
        panel_cols = [symbol for symbol in cols if symbol in panel.scores.columns]
        if not panel_cols:
            continue
        factor_score_frames.append(
            panel.scores.select(["timestamp", *panel_cols])
            .unpivot(
                index="timestamp",
                variable_name="symbol",
                value_name="score",
            )
            .with_columns(pl.lit(str(factor)).alias("factor"))
            .select(["timestamp", "symbol", "factor", "score"])
        )
    if factor_score_frames:
        pl.concat(factor_score_frames, how="vertical").write_parquet(
            run_path / "factor_scores.parquet"
        )

    composite = combine_factor_panels(research.panels, weights)
    composite_cols = [symbol for symbol in cols if symbol in composite.columns]
    if not composite_cols or composite.is_empty():
        return _diagnostic_artifacts(run_path)

    composite_scores = (
        composite.select(["timestamp", *composite_cols])
        .unpivot(
            index="timestamp",
            variable_name="symbol",
            value_name="composite_score",
        )
        .with_columns(
            pl.col("composite_score")
            .rank("ordinal", descending=True)
            .over("timestamp")
            .alias("rank")
        )
        .sort(["timestamp", "rank", "symbol"])
    )
    composite_scores.write_parquet(run_path / "composite_scores.parquet")

    rebalance_dates = _rebalance_signal_timestamps(backtest_result)
    if not rebalance_dates:
        rebalance_dates = [composite["timestamp"].max()]
    composite_by_timestamp = {
        row["timestamp"]: row
        for row in composite.select(["timestamp", *composite_cols]).to_dicts()
    }
    bucket_rows = []
    for timestamp in rebalance_dates:
        score_row = composite_by_timestamp.get(timestamp)
        if score_row is None:
            continue
        scores = {symbol: score_row.get(symbol) for symbol in composite_cols}
        for item in build_bucket_constituents(
            scores,
            config.bucket_policy,
            asset_classes=data_check.resolved_universe.asset_classes,
        ):
            bucket_rows.append({"timestamp": timestamp, **item.__dict__})
    if bucket_rows:
        rebalance_buckets = pl.DataFrame(bucket_rows).sort(["timestamp", "rank", "symbol"])
        rebalance_buckets.write_parquet(run_path / "rebalance_buckets.parquet")
        latest_ts = rebalance_buckets["timestamp"].max()
        rebalance_buckets.filter(pl.col("timestamp") == latest_ts).write_parquet(
            run_path / "latest_bucket.parquet"
        )
    return _diagnostic_artifacts(run_path)


def _diagnostic_artifacts(run_path: Path) -> dict[str, str]:
    artifacts = {}
    for name, filename in {
        "factor_weights_json": "factor_weights.json",
        "factor_weights": "factor_weights.parquet",
        "factor_scores": "factor_scores.parquet",
        "composite_scores": "composite_scores.parquet",
        "rebalance_buckets": "rebalance_buckets.parquet",
        "latest_bucket": "latest_bucket.parquet",
    }.items():
        path = run_path / filename
        if path.exists():
            artifacts[name] = str(path)
    return artifacts


def _rebalance_signal_timestamps(backtest_result: object) -> list[Any]:
    history = getattr(backtest_result, "selection_history", pl.DataFrame())
    if history is None or history.is_empty():
        return []
    timestamp_col = "signal_timestamp" if "signal_timestamp" in history.columns else "timestamp"
    return (
        history.select(pl.col(timestamp_col).unique().sort())
        .to_series()
        .to_list()
    )


def _portfolio_factor_inputs(
    specs: list[FactorSpec],
    weights: dict[str, float],
    *,
    tradable_symbols: list[str],
) -> tuple[list[FactorSpec], dict[str, float]]:
    benchmark_dependent = {"relative_strength", "beta", "correlation"}
    active_specs = [
        spec
        for spec in specs
        if float(weights.get(spec.name, 0.0)) > 0
        and str(spec.params.get("formula", spec.name)) not in benchmark_dependent
    ]
    if not active_specs:
        active_specs = [
            spec
            for spec in specs
            if str(spec.params.get("formula", spec.name)) not in benchmark_dependent
        ]
    if not active_specs:
        active_specs = list(specs)
    active_weights = {spec.name: float(weights.get(spec.name, 0.0)) for spec in active_specs}
    total = sum(active_weights.values())
    if total <= 0:
        active_weights = {spec.name: 1.0 / len(active_specs) for spec in active_specs}
    else:
        active_weights = {name: value / total for name, value in active_weights.items()}
    return active_specs, active_weights


def _portfolio_weighting(method: str) -> str:
    return {
        "long_only_top_k": "top_k",
        "top_k": "top_k",
        "top_quantile": "top_quantile",
        "score_weighted": "score_weighted",
        "softmax": "softmax",
        "sector_neutral_top_k": "top_k",
        "long_short_quantiles": "top_quantile",
    }.get(method, "top_k")


def _backtest_config(
    config: AlphaExperimentConfig,
    data_check: DataCheckResult,
    *,
    suffix: str,
) -> BacktestConfig:
    policy = config.portfolio_policy
    bt = config.backtest
    return BacktestConfig(
        name=f"{config.name}_{suffix}",
        symbols=data_check.resolved_universe.symbols,
        start_date=config.date_range.start or str(data_check.rows["first_bar"].min())[:10],
        end_date=config.date_range.end,
        initial_capital=float(bt.get("capital", 100_000.0)),
        rebalance_frequency=str(bt.get("rebalance", config.bucket_policy.rebalance_frequency)),
        allocation_lookback=int(bt.get("lookback", 120)),
        slippage_bps=float(bt.get("slippage_bps", config.bucket_policy.cost_bps)),
        min_rebalance_drift=float(bt.get("min_rebalance_drift", 0.0)),
        benchmark=data_check.resolved_universe.benchmark,
        layer=config.data_layer,
        execution_lag_bars=int(bt.get("execution_lag", 0)),
        rebalance_day=str(bt.get("rebalance_day", "first")),  # type: ignore[arg-type]
        max_weight=config.bucket_policy.max_weight or policy.get("max_weight"),
        max_turnover=policy.get("max_turnover", config.bucket_policy.turnover_cap),
        min_cash=float(policy.get("min_cash", 0.0)),
        max_cash=float(policy.get("max_cash", 1.0)),
        max_weights=data_check.resolved_universe.max_weights,
        asset_classes=data_check.resolved_universe.asset_classes,
        asset_class_caps={
            str(k): float(v)
            for k, v in {
                **config.bucket_policy.asset_class_caps,
                **policy.get("asset_class_caps", {}),
            }.items()
        },
    )


def _forward_validation(
    config: AlphaExperimentConfig,
    data_check: DataCheckResult,
    price_matrix: pl.DataFrame,
    model: MultiFactorModel,
    train_prices: pl.DataFrame,
    holdout_prices: pl.DataFrame,
) -> dict[str, Any]:
    if (
        config.holdout_range is None
        or config.holdout_range.start is None
        or holdout_prices.is_empty()
    ):
        return {
            "configured": False,
            "passed": not bool(config.approval_gates.get("require_holdout", False)),
            "message": "No holdout configured",
        }
    train_cfg = _backtest_config(config, data_check, suffix="train")
    train_cfg.end_date = str(train_prices["timestamp"].max())[:10]
    holdout_cfg = _backtest_config(config, data_check, suffix="holdout")
    holdout_cfg.start_date = config.holdout_range.start
    holdout_cfg.end_date = config.holdout_range.end
    train_result = PortfolioBacktester(price_matrix).run(train_cfg, model)
    holdout_result = PortfolioBacktester(price_matrix).run(holdout_cfg, model)
    train_sharpe = float(train_result.metrics.get("sharpe", 0.0))
    holdout_sharpe = float(holdout_result.metrics.get("sharpe", 0.0))
    return {
        "configured": True,
        "train_start": str(train_prices["timestamp"].min())[:10],
        "train_end": str(train_prices["timestamp"].max())[:10],
        "holdout_start": config.holdout_range.start,
        "holdout_end": str(holdout_prices["timestamp"].max())[:10],
        "training_ends_before_holdout": str(train_prices["timestamp"].max())[:10]
        < config.holdout_range.start,
        "train_metrics": _headline_metrics(train_result.metrics),
        "holdout_metrics": _headline_metrics(holdout_result.metrics),
        "sharpe_degradation": train_sharpe - holdout_sharpe,
        "passed": holdout_sharpe >= float(config.approval_gates.get("min_holdout_sharpe", -10.0)),
    }


def _headline_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    keys = [
        "total_return_pct",
        "cagr_pct",
        "sharpe",
        "sortino",
        "max_drawdown_pct",
        "total_turnover_pct",
        "average_rebalance_size_pct",
        "rebalance_cost_pct",
        "executed_rebalance_count",
    ]
    return {key: float(metrics.get(key, 0.0)) for key in keys}


def _summary_frame(
    metrics: dict[str, Any],
    forward_validation: dict[str, Any],
    risk_summary: dict[str, Any],
) -> pl.DataFrame:
    holdout = forward_validation.get("holdout_metrics", {})
    row = {
        **_headline_metrics(metrics),
        "excess_cagr_pct": float(metrics.get("excess_cagr_pct", 0.0)),
        "down_capture_pct": float(metrics.get("down_capture_pct", 0.0)),
        "holdout_sharpe": holdout.get("sharpe"),
        "holdout_cagr_pct": holdout.get("cagr_pct"),
        "holdout_max_drawdown_pct": holdout.get("max_drawdown_pct"),
        "risk_prob_loss": risk_summary.get("prob_loss"),
        "risk_prob_drawdown_20": risk_summary.get("prob_drawdown_20"),
        "risk_expected_shortfall_terminal_wealth": risk_summary.get(
            "expected_shortfall_terminal_wealth"
        ),
    }
    return pl.DataFrame([row])


def _evaluate_approval(
    config: AlphaExperimentConfig,
    summary: dict[str, Any],
    forward_validation: dict[str, Any],
    risk_summary: dict[str, Any],
) -> dict[str, Any]:
    gates = config.approval_gates
    checks = [
        _min_gate("min_sharpe", summary.get("sharpe"), gates.get("min_sharpe")),
        _min_gate("min_sortino", summary.get("sortino"), gates.get("min_sortino")),
        _min_gate(
            "min_excess_cagr_pct", summary.get("excess_cagr_pct"), gates.get("min_excess_cagr_pct")
        ),
        _max_loss_gate(
            "max_drawdown_pct", summary.get("max_drawdown_pct"), gates.get("max_drawdown_pct")
        ),
        _max_gate(
            "max_turnover_pct", summary.get("total_turnover_pct"), gates.get("max_turnover_pct")
        ),
        _max_gate(
            "max_average_turnover_pct",
            summary.get("average_rebalance_size_pct"),
            gates.get("max_average_turnover_pct"),
        ),
        _max_gate("max_cost_pct", summary.get("rebalance_cost_pct"), gates.get("max_cost_pct")),
        _max_gate(
            "max_down_capture_pct",
            summary.get("down_capture_pct"),
            gates.get("max_down_capture_pct"),
        ),
        _min_gate(
            "min_rebalances", summary.get("executed_rebalance_count"), gates.get("min_rebalances")
        ),
    ]
    if bool(gates.get("require_holdout", False)):
        checks.append(
            {
                "name": "require_holdout",
                "passed": bool(forward_validation.get("configured"))
                and bool(forward_validation.get("training_ends_before_holdout")),
                "actual": forward_validation.get("holdout_start"),
                "threshold": "configured before run",
                "message": forward_validation.get("message", ""),
            }
        )
    if risk_summary:
        checks.extend(
            [
                _max_gate(
                    "max_risk_prob_loss",
                    risk_summary.get("prob_loss"),
                    gates.get("max_risk_prob_loss"),
                ),
                _max_gate(
                    "max_risk_prob_drawdown_20",
                    risk_summary.get("prob_drawdown_20"),
                    gates.get("max_risk_prob_drawdown_20"),
                ),
                _min_gate(
                    "min_expected_shortfall_wealth",
                    risk_summary.get("expected_shortfall_terminal_wealth"),
                    gates.get("min_expected_shortfall_wealth"),
                ),
            ]
        )
    checks = [check for check in checks if check["threshold"] is not None]
    passed = all(bool(check["passed"]) for check in checks)
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "checks": checks,
    }


def _min_gate(name: str, actual: object, threshold: object) -> dict[str, Any]:
    value = _float_or_none(actual)
    target = _float_or_none(threshold)
    return {
        "name": name,
        "passed": True if target is None else (value is not None and value >= target),
        "actual": value,
        "threshold": target,
        "message": "",
    }


def _max_gate(name: str, actual: object, threshold: object) -> dict[str, Any]:
    value = _float_or_none(actual)
    target = _float_or_none(threshold)
    return {
        "name": name,
        "passed": True if target is None else (value is not None and value <= target),
        "actual": value,
        "threshold": target,
        "message": "",
    }


def _max_loss_gate(name: str, actual: object, threshold: object) -> dict[str, Any]:
    value = _float_or_none(actual)
    target = _float_or_none(threshold)
    return {
        "name": name,
        "passed": True if target is None else (value is not None and value >= target),
        "actual": value,
        "threshold": target,
        "message": "drawdown must be less severe than threshold",
    }


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None
