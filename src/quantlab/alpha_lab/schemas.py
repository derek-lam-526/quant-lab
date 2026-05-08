"""Typed configuration for alpha research experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class DateRangeConfig(BaseModel):
    """Optional date interval used for research and validation."""

    model_config = ConfigDict(extra="forbid")

    start: str | None = None
    end: str | None = None

    @field_validator("start", "end", mode="before")
    @classmethod
    def _open_ended_aliases(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() in {
            "",
            "latest",
            "none",
            "null",
            "n/a",
        }:
            return None
        return value


class BucketPolicyConfig(BaseModel):
    """How factor scores are converted into tradable constituent buckets."""

    model_config = ConfigDict(extra="forbid")

    method: Literal[
        "long_only_top_k",
        "top_k",
        "top_quantile",
        "score_weighted",
        "softmax",
        "long_short_quantiles",
        "sector_neutral_top_k",
    ] = "long_only_top_k"
    top_k: int = 5
    top_quantile: float = 0.30
    min_assets: int = 2
    max_weight: float | None = None
    asset_class_caps: dict[str, float] = Field(default_factory=dict)
    turnover_cap: float | None = None
    rebalance_frequency: str = "monthly"
    cost_bps: float = 5.0
    tie_method: Literal["symbol", "score"] = "symbol"

    @field_validator("top_k", "min_assets")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("bucket sizes must be positive")
        return value

    @field_validator("top_quantile")
    @classmethod
    def _valid_quantile(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("top_quantile must be in (0, 1]")
        return value


class AlphaExperimentConfig(BaseModel):
    """Decision-complete alpha experiment specification."""

    model_config = ConfigDict(extra="forbid")

    name: str = "alpha_experiment"
    hypothesis: str = ""
    universe: str
    benchmark: str | None = None
    symbols: list[str] = Field(default_factory=list)
    data_layer: str = "bronze"
    date_range: DateRangeConfig = Field(default_factory=DateRangeConfig)
    holdout_range: DateRangeConfig | None = None
    factors: list[str] = Field(default_factory=lambda: ["momentum", "low_vol", "trend"])
    factor_grid: dict[str, dict[str, Any]] = Field(default_factory=dict)
    preprocessing: dict[str, Any] = Field(
        default_factory=lambda: {
            "winsorize_pct": 0.01,
            "zscore_method": "standard",
        }
    )
    horizons: list[int] = Field(default_factory=lambda: [21, 63, 126])
    bucket_policy: BucketPolicyConfig = Field(default_factory=BucketPolicyConfig)
    portfolio_policy: dict[str, Any] = Field(default_factory=dict)
    backtest: dict[str, Any] = Field(
        default_factory=lambda: {
            "capital": 100_000.0,
            "rebalance": "monthly",
            "slippage_bps": 5.0,
            "lookback": 120,
        }
    )
    walk_forward: dict[str, Any] = Field(
        default_factory=lambda: {
            "train_window": 756,
            "test_window": 252,
        }
    )
    risk: dict[str, Any] = Field(
        default_factory=lambda: {
            "enabled": False,
            "method": "stationary_bootstrap",
            "sims": 250,
            "seed": 42,
        }
    )
    approval_gates: dict[str, Any] = Field(
        default_factory=lambda: {
            "min_sharpe": 0.0,
            "max_drawdown_pct": -50.0,
            "max_turnover_pct": 500.0,
            "max_average_turnover_pct": 150.0,
            "require_holdout": False,
        }
    )

    @field_validator("horizons")
    @classmethod
    def _valid_horizons(cls, value: list[int]) -> list[int]:
        if not value or any(v < 1 for v in value):
            raise ValueError("horizons must contain positive integers")
        return sorted({int(v) for v in value})

    @field_validator("factors")
    @classmethod
    def _valid_factors(cls, value: list[str]) -> list[str]:
        clean = [str(item).strip() for item in value if str(item).strip()]
        if not clean:
            raise ValueError("at least one factor is required")
        return clean

    @classmethod
    def from_yaml(cls, path: str | Path) -> AlphaExperimentConfig:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError("alpha experiment config must be a YAML mapping")
        alpha_payload = payload.get("alpha", payload)
        if not isinstance(alpha_payload, dict):
            raise ValueError("alpha experiment config must be a YAML mapping")
        return cls.model_validate(alpha_payload)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json", exclude_none=True), sort_keys=False)
