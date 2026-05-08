"""Guided alpha config creation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from quantlab.alpha_lab.options import option_records, valid_choice_map
from quantlab.alpha_lab.schemas import AlphaExperimentConfig
from quantlab.factor_lab.registry import FACTOR_REGISTRY
from quantlab.qdata.universe import list_universes, load_universe
from quantlab.risk_lab.registry import SUPPORTED_RISK_METHODS


@dataclass(frozen=True)
class AlphaInitTemplate:
    """Opinionated defaults for a starter alpha config."""

    name: str
    description: str
    factors: tuple[str, ...]
    bucket_method: str
    risk_enabled: bool = False
    risk_method: str = "stationary_bootstrap"
    bucket_policy: dict[str, Any] = field(default_factory=dict)
    backtest: dict[str, Any] = field(default_factory=dict)
    approval_gates: dict[str, Any] = field(default_factory=dict)


INIT_TEMPLATES: dict[str, AlphaInitTemplate] = {
    "balanced_rotation": AlphaInitTemplate(
        name="balanced_rotation",
        description="Balanced long-only rotation using momentum, low volatility, and trend.",
        factors=("momentum", "low_vol", "trend"),
        bucket_method="long_only_top_k",
        bucket_policy={"top_k": 5, "min_assets": 2, "rebalance_frequency": "monthly"},
        backtest={
            "capital": 100_000.0,
            "rebalance": "monthly",
            "slippage_bps": 5.0,
            "lookback": 120,
        },
        approval_gates={
            "min_sharpe": 0.0,
            "max_drawdown_pct": -50.0,
            "max_turnover_pct": 500.0,
            "max_average_turnover_pct": 150.0,
            "require_holdout": True,
        },
    ),
    "broad_softmax": AlphaInitTemplate(
        name="broad_softmax",
        description="Broad long-only portfolio where scores become smooth positive weights.",
        factors=("momentum", "low_vol", "trend", "carry"),
        bucket_method="softmax",
        bucket_policy={
            "top_k": 10,
            "top_quantile": 1.0,
            "min_assets": 2,
            "max_weight": 0.35,
            "rebalance_frequency": "monthly",
        },
        backtest={
            "capital": 100_000.0,
            "rebalance": "monthly",
            "slippage_bps": 5.0,
            "lookback": 120,
        },
        approval_gates={
            "min_sharpe": 0.0,
            "max_drawdown_pct": -50.0,
            "max_turnover_pct": 500.0,
            "max_average_turnover_pct": 150.0,
            "require_holdout": True,
        },
    ),
    "concentrated_top_k": AlphaInitTemplate(
        name="concentrated_top_k",
        description="Concentrated top-ranked portfolio for small, high-conviction buckets.",
        factors=("momentum", "trend", "relative_strength"),
        bucket_method="long_only_top_k",
        bucket_policy={
            "top_k": 3,
            "min_assets": 2,
            "max_weight": 0.50,
            "rebalance_frequency": "monthly",
        },
        backtest={
            "capital": 100_000.0,
            "rebalance": "monthly",
            "slippage_bps": 5.0,
            "lookback": 120,
        },
        approval_gates={
            "min_sharpe": 0.0,
            "max_drawdown_pct": -50.0,
            "max_turnover_pct": 500.0,
            "max_average_turnover_pct": 150.0,
            "require_holdout": True,
        },
    ),
    "long_short_research": AlphaInitTemplate(
        name="long_short_research",
        description="Research template for long top quantile and short bottom quantile portfolios.",
        factors=("momentum", "low_vol", "short_reversal"),
        bucket_method="long_short_quantiles",
        bucket_policy={"top_quantile": 0.30, "min_assets": 4, "rebalance_frequency": "monthly"},
        backtest={
            "capital": 100_000.0,
            "rebalance": "monthly",
            "slippage_bps": 5.0,
            "lookback": 120,
        },
        approval_gates={
            "min_sharpe": 0.0,
            "max_drawdown_pct": -50.0,
            "max_turnover_pct": 500.0,
            "max_average_turnover_pct": 250.0,
            "require_holdout": True,
        },
    ),
}


def build_alpha_init_config(
    *,
    universe: str,
    name: str | None = None,
    factors: Sequence[str] | None = None,
    bucket_method: str | None = None,
    risk_method: str | None = None,
    risk_enabled: bool | None = None,
    template: str = "balanced_rotation",
    date_start: str | None = None,
    date_end: str | None = None,
    holdout_start: str | None = "2021-01-01",
    holdout_end: str | None = None,
    bucket_overrides: dict[str, Any] | None = None,
    backtest_overrides: dict[str, Any] | None = None,
    risk_overrides: dict[str, Any] | None = None,
) -> AlphaExperimentConfig:
    """Build a validated starter alpha config from registry-backed choices."""

    template_config = get_init_template(template)
    u = load_universe(universe)
    factor_list = list(factors or template_config.factors)
    selected_bucket_method = bucket_method or template_config.bucket_method
    selected_risk_method = risk_method or template_config.risk_method
    selected_risk_enabled = template_config.risk_enabled if risk_enabled is None else risk_enabled
    _validate_init_choices(
        factors=factor_list,
        bucket_method=selected_bucket_method,
        risk_method=selected_risk_method,
    )

    bucket_policy = {"method": selected_bucket_method, **template_config.bucket_policy}
    bucket_policy["method"] = selected_bucket_method
    if bucket_overrides:
        bucket_policy.update(bucket_overrides)

    backtest = dict(template_config.backtest)
    if backtest_overrides:
        backtest.update(backtest_overrides)

    risk = {
        "enabled": bool(selected_risk_enabled),
        "method": selected_risk_method,
        "sims": 250,
        "seed": 42,
    }
    if risk_overrides:
        risk.update(risk_overrides)
    holdout_range = (
        None
        if holdout_start is None and holdout_end is None
        else {"start": holdout_start, "end": holdout_end}
    )
    approval_gates = dict(template_config.approval_gates)
    if holdout_range is None:
        approval_gates["require_holdout"] = False

    return AlphaExperimentConfig(
        name=name or f"{universe}_alpha",
        hypothesis=(
            f"{universe} assets with strong medium-term momentum, low realized "
            "volatility, and positive trend should outperform over 1-3 month horizons."
        ),
        universe=universe,
        benchmark=u.benchmark,
        date_range={
            "start": date_start or u.start_date,
            "end": date_end if date_end is not None else u.end_date,
        },
        holdout_range=holdout_range,
        factors=factor_list,
        factor_grid={
            factor: FACTOR_REGISTRY[factor].example_grid
            for factor in factor_list
            if FACTOR_REGISTRY[factor].example_grid
        },
        bucket_policy=bucket_policy,
        backtest=backtest,
        risk=risk,
        approval_gates=approval_gates,
    )


def run_alpha_init_wizard(
    *,
    console: Console,
    output: Path,
    universe: str | None,
    name: str | None,
    template: str,
    force: bool,
) -> AlphaExperimentConfig:
    """Prompt for an alpha config and return the validated result."""

    console.print(
        Panel(
            "[bold cyan]Alpha Config Wizard[/bold cyan]\n"
            "Choose options by number or name. For factors, use comma-separated values like 1,2,4.",
            border_style="cyan",
        )
    )

    universe_name = universe or _prompt_universe(console)
    selected_template = _prompt_template(console, default=template)
    template_config = get_init_template(selected_template)
    u = load_universe(universe_name)
    _print_universe_summary(console, universe_name)

    factors = prompt_multi_choice(
        "Choose factors",
        options=list(FACTOR_REGISTRY),
        default=[factor for factor in template_config.factors if factor in FACTOR_REGISTRY],
        console=console,
        descriptions={name: definition.description for name, definition in FACTOR_REGISTRY.items()},
    )
    bucket_method = prompt_single_choice(
        "Choose bucket method",
        options=valid_choice_map()["bucket_policy.method"],
        default=template_config.bucket_method,
        console=console,
        descriptions=_option_descriptions("bucket-policy"),
    )
    bucket_overrides = _prompt_bucket_overrides(bucket_method, template_config.bucket_policy)
    rebalance = prompt_single_choice(
        "Choose rebalance frequency",
        options=valid_choice_map()["bucket_policy.rebalance_frequency"],
        default=str(bucket_overrides.get("rebalance_frequency", "monthly")),
        console=console,
    )
    bucket_overrides["rebalance_frequency"] = rebalance

    date_start = _prompt_optional_text("Research start date", default=u.start_date)
    date_end = _prompt_optional_text("Research end date", default=u.end_date)
    configure_holdout = typer.confirm("Configure holdout range?", default=True)
    holdout_start = (
        _prompt_optional_text("Holdout start date", default="2021-01-01")
        if configure_holdout
        else None
    )
    holdout_end = (
        _prompt_optional_text("Holdout end date", default=None)
        if configure_holdout
        else None
    )

    risk_enabled = typer.confirm(
        "Enable risk simulation in this starter config?",
        default=template_config.risk_enabled,
    )
    risk_method = template_config.risk_method
    risk_overrides: dict[str, Any] = {}
    if risk_enabled:
        risk_method = prompt_single_choice(
            "Choose risk method",
            options=list(SUPPORTED_RISK_METHODS),
            default=template_config.risk_method,
            console=console,
            descriptions={
                name: definition.description
                for name, definition in SUPPORTED_RISK_METHODS.items()
            },
        )
        risk_overrides = {
            "sims": _prompt_int("Risk simulations", default=250),
            "seed": _prompt_int("Risk seed", default=42),
        }
    backtest_overrides = {
        "rebalance": rebalance,
        "capital": _prompt_float(
            "Initial capital",
            default=float(template_config.backtest.get("capital", 100_000.0)),
        ),
        "slippage_bps": _prompt_float(
            "Slippage bps",
            default=float(template_config.backtest.get("slippage_bps", 5.0)),
        ),
        "lookback": _prompt_int(
            "Backtest lookback bars",
            default=int(template_config.backtest.get("lookback", 120)),
        ),
    }

    config = build_alpha_init_config(
        universe=universe_name,
        name=name,
        factors=factors,
        bucket_method=bucket_method,
        risk_method=risk_method,
        risk_enabled=risk_enabled,
        template=selected_template,
        date_start=date_start,
        date_end=date_end,
        holdout_start=holdout_start,
        holdout_end=holdout_end,
        bucket_overrides=bucket_overrides,
        backtest_overrides=backtest_overrides,
        risk_overrides=risk_overrides,
    )
    _print_config_preview(console, config, output)
    if output.exists() and not force:
        if not typer.confirm(f"{output} already exists. Overwrite?", default=False):
            raise typer.Abort()
    if not typer.confirm("Write this alpha YAML?", default=True):
        raise typer.Abort()
    return config


def get_init_template(name: str) -> AlphaInitTemplate:
    """Return an init template by name."""

    try:
        return INIT_TEMPLATES[name]
    except KeyError as exc:
        choices = ", ".join(INIT_TEMPLATES)
        raise typer.BadParameter(f"unknown template '{name}'. Valid templates: {choices}") from exc


def prompt_single_choice(
    label: str,
    *,
    options: Sequence[str],
    default: str,
    console: Console,
    descriptions: dict[str, str] | None = None,
) -> str:
    """Prompt for exactly one choice by number or name."""

    option_list = list(options)
    _print_choice_table(console, label, option_list, descriptions=descriptions, defaults=[default])
    while True:
        raw = typer.prompt(label, default=default)
        tokens = _split_choice_tokens(str(raw))
        if len(tokens) != 1:
            console.print(
                "[yellow]This setting accepts one option only. "
                "Enter a number or name.[/yellow]"
            )
            continue
        choice = _resolve_choice(tokens[0], option_list)
        if choice is not None:
            return choice
        console.print(f"[yellow]Unknown choice '{tokens[0]}'. Try one listed above.[/yellow]")


def prompt_multi_choice(
    label: str,
    *,
    options: Sequence[str],
    default: Sequence[str],
    console: Console,
    descriptions: dict[str, str] | None = None,
) -> list[str]:
    """Prompt for one or more choices by number or name."""

    option_list = list(options)
    default_list = [item for item in default if item in option_list]
    _print_choice_table(
        console,
        label,
        option_list,
        descriptions=descriptions,
        defaults=default_list,
    )
    while True:
        raw = typer.prompt(label, default=",".join(default_list))
        tokens = _split_choice_tokens(str(raw))
        selected: list[str] = []
        invalid: list[str] = []
        for token in tokens:
            choice = _resolve_choice(token, option_list)
            if choice is None:
                invalid.append(token)
            elif choice not in selected:
                selected.append(choice)
        if invalid:
            console.print(
                f"[yellow]Unknown choices: {', '.join(invalid)}. "
                "Try numbers or names listed above.[/yellow]"
            )
            continue
        if selected:
            return selected
        console.print("[yellow]Choose at least one option.[/yellow]")


def _prompt_universe(console: Console) -> str:
    universes = list_universes()
    if not universes:
        raise typer.BadParameter("no universe configs found in configs/universes")
    descriptions = {}
    for name in universes:
        try:
            descriptions[name] = load_universe(name).description
        except Exception:
            descriptions[name] = ""
    return prompt_single_choice(
        "Choose universe",
        options=universes,
        default=universes[0],
        console=console,
        descriptions=descriptions,
    )


def _prompt_template(console: Console, *, default: str) -> str:
    default_name = default if default in INIT_TEMPLATES else "balanced_rotation"
    return prompt_single_choice(
        "Choose template",
        options=list(INIT_TEMPLATES),
        default=default_name,
        console=console,
        descriptions={name: item.description for name, item in INIT_TEMPLATES.items()},
    )


def _prompt_bucket_overrides(method: str, defaults: dict[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if method in {"long_only_top_k", "top_k", "sector_neutral_top_k", "softmax"}:
        overrides["top_k"] = _prompt_int("Top K assets", default=int(defaults.get("top_k", 5)))
    if method in {"top_quantile", "score_weighted", "softmax", "long_short_quantiles"}:
        overrides["top_quantile"] = _prompt_float(
            "Top quantile",
            default=float(defaults.get("top_quantile", 0.30)),
        )
    overrides["min_assets"] = _prompt_int(
        "Minimum assets",
        default=int(defaults.get("min_assets", 2)),
    )
    max_weight = _prompt_optional_float("Max asset weight", default=defaults.get("max_weight"))
    if max_weight is not None:
        overrides["max_weight"] = max_weight
    return overrides


def _prompt_int(label: str, *, default: int) -> int:
    while True:
        raw = typer.prompt(label, default=str(default))
        try:
            return int(str(raw))
        except ValueError:
            typer.echo("Enter a whole number.")


def _prompt_float(label: str, *, default: float) -> float:
    while True:
        raw = typer.prompt(label, default=str(default))
        try:
            return float(str(raw))
        except ValueError:
            typer.echo("Enter a number.")


def _prompt_optional_float(label: str, *, default: object) -> float | None:
    default_text = "" if default is None else str(default)
    while True:
        raw = typer.prompt(label, default=default_text, show_default=default is not None)
        value = _none_if_blank(str(raw))
        if value is None:
            return None
        try:
            return float(value)
        except ValueError:
            typer.echo("Enter a number, or leave blank.")


def _prompt_optional_text(label: str, *, default: str | None) -> str | None:
    raw = typer.prompt(label, default=default or "", show_default=default is not None)
    return _none_if_blank(str(raw))


def _none_if_blank(value: str) -> str | None:
    clean = value.strip()
    if not clean or clean.lower() in {"latest", "none", "null", "n/a"}:
        return None
    return clean


def _validate_init_choices(*, factors: Sequence[str], bucket_method: str, risk_method: str) -> None:
    choices = valid_choice_map()
    for factor in factors:
        if factor not in FACTOR_REGISTRY:
            raise typer.BadParameter(_choice_error("factors", factor, choices["factors"]))
    if bucket_method not in choices["bucket_policy.method"]:
        raise typer.BadParameter(
            _choice_error(
                "bucket_policy.method",
                bucket_method,
                choices["bucket_policy.method"],
            )
        )
    if risk_method not in SUPPORTED_RISK_METHODS:
        raise typer.BadParameter(_choice_error("risk.method", risk_method, choices["risk.method"]))


def _print_choice_table(
    console: Console,
    title: str,
    options: Sequence[str],
    *,
    descriptions: dict[str, str] | None = None,
    defaults: Sequence[str] = (),
) -> None:
    table = Table(title=title, header_style="bold cyan")
    table.add_column("#", justify="right")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Description")
    default_set = set(defaults)
    table.add_column("Default", justify="center")
    for idx, option in enumerate(options, start=1):
        table.add_row(
            str(idx),
            option,
            (descriptions or {}).get(option, ""),
            "yes" if option in default_set else "",
        )
    console.print(table)


def _print_universe_summary(console: Console, universe: str) -> None:
    u = load_universe(universe)
    console.print(
        Panel(
            f"[bold]Universe:[/bold] {universe}\n"
            f"Benchmark: {u.benchmark} | Symbols: {len(u.symbols)} | "
            f"Dates: {u.start_date} to {u.end_date or 'latest'}",
            border_style="blue",
        )
    )


def _print_config_preview(console: Console, config: AlphaExperimentConfig, output: Path) -> None:
    table = Table(title="Alpha YAML Preview", header_style="bold cyan")
    table.add_column("Setting")
    table.add_column("Value")
    table.add_row("Output", str(output))
    table.add_row("Name", config.name)
    table.add_row("Universe", config.universe)
    table.add_row("Benchmark", str(config.benchmark or "n/a"))
    table.add_row("Factors", ", ".join(config.factors))
    table.add_row("Bucket Method", config.bucket_policy.method)
    table.add_row("Rebalance", config.bucket_policy.rebalance_frequency)
    table.add_row(
        "Date Range",
        f"{config.date_range.start or 'n/a'} to {config.date_range.end or 'latest'}",
    )
    holdout = config.holdout_range
    table.add_row(
        "Holdout",
        "disabled"
        if holdout is None
        else f"{holdout.start or 'n/a'} to {holdout.end or 'latest'}",
    )
    table.add_row(
        "Risk",
        f"{'enabled' if config.risk.get('enabled') else 'disabled'} / "
        f"{config.risk.get('method')}",
    )
    console.print(table)
    _print_approval_gate_guide(console, config.approval_gates)


def _print_approval_gate_guide(console: Console, gates: dict[str, Any]) -> None:
    table = Table(title="Approval Gates", header_style="bold cyan")
    table.add_column("Gate", style="cyan", no_wrap=True)
    table.add_column("Default")
    table.add_column("Meaning")
    descriptions = {
        "min_sharpe": "Minimum full-period Sharpe ratio.",
        "max_drawdown_pct": "Worst allowed drawdown. Negative values mean losses.",
        "max_turnover_pct": "Maximum total turnover across the full backtest.",
        "max_average_turnover_pct": "Maximum average turnover per executed rebalance.",
        "require_holdout": "Require a preconfigured holdout period before approval.",
    }
    for gate, description in descriptions.items():
        if gate in gates:
            table.add_row(gate, str(gates.get(gate)), description)
    console.print(table)


def _option_descriptions(category: str) -> dict[str, str]:
    return {record.name: record.description for record in option_records(category)}


def _split_choice_tokens(value: str) -> list[str]:
    return [token.strip() for token in value.split(",") if token.strip()]


def _resolve_choice(token: str, options: Sequence[str]) -> str | None:
    if token.isdigit():
        idx = int(token)
        if 1 <= idx <= len(options):
            return options[idx - 1]
        return None
    normalized = _normalize_choice(token)
    for option in options:
        if option == token or _normalize_choice(option) == normalized:
            return option
    return None


def _choice_error(field: str, value: str, choices: list[str]) -> str:
    return f"{field}: unknown value '{value}'. Valid values: {', '.join(choices)}."


def _normalize_choice(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())
