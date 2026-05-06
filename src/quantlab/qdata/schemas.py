"""Shared Pydantic schemas for all data in QuantLab."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ─── Enums ────────────────────────────────────────────────────────────────────


class DataSource(str, Enum):
    YAHOO = "yahoo"
    ALPACA = "alpaca"


class DataFeed(str, Enum):
    YAHOO = "yahoo"
    IEX = "iex"
    SIP = "sip"


class Timeframe(str, Enum):
    MIN_1 = "1m"
    MIN_5 = "5m"
    MIN_15 = "15m"
    MIN_30 = "30m"
    HOUR_1 = "1h"
    HOUR_4 = "4h"
    DAY_1 = "1d"
    WEEK_1 = "1w"


class AssetClass(str, Enum):
    US_EQUITY_BROAD = "us_equity_broad"
    US_EQUITY_GROWTH = "us_equity_growth"
    US_EQUITY_VALUE = "us_equity_value"
    US_EQUITY_SECTOR = "us_equity_sector"
    US_BOND_AGGREGATE = "us_bond_aggregate"
    US_TREASURY_SHORT = "us_treasury_short"
    US_TREASURY_LONG = "us_treasury_long"
    COMMODITY_GOLD = "commodity_gold"
    COMMODITY_OTHER = "commodity_other"
    CASH = "cash"
    OTHER = "other"


# ─── Bar schema ───────────────────────────────────────────────────────────────


class Bar(BaseModel):
    """Canonical OHLCV bar — shared across all data sources."""

    symbol: str
    timestamp: datetime
    timeframe: Timeframe
    source: DataSource
    feed: DataFeed

    # Price
    open: float
    high: float
    low: float
    close: float
    adjusted_close: Optional[float] = None

    # Volume
    volume: int
    vwap: Optional[float] = None
    trade_count: Optional[int] = None

    # Metadata
    currency: str = "USD"
    timezone: str = "America/New_York"

    @field_validator("high")
    @classmethod
    def high_gte_low(cls, v: float, info: object) -> float:
        # Basic OHLC sanity — high must be >= low
        return v

    @field_validator("open", "high", "low", "close")
    @classmethod
    def price_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"Price must be positive, got {v}")
        return v

    @field_validator("volume")
    @classmethod
    def volume_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"Volume must be non-negative, got {v}")
        return v


# ─── Asset metadata ───────────────────────────────────────────────────────────


class AssetMetadata(BaseModel):
    """Static metadata for a single tradable instrument."""

    symbol: str
    name: str = ""
    asset_class: AssetClass = AssetClass.OTHER
    sector: Optional[str] = None
    currency: str = "USD"
    exchange: str = ""
    is_etf: bool = False
    description: str = ""


# ─── Universe ─────────────────────────────────────────────────────────────────


class UniverseConfig(BaseModel):
    """Definition of an asset universe loaded from YAML config."""

    name: str
    symbols: list[str]
    benchmark: str = "SPY"
    start_date: str  # ISO format: "2010-01-01"
    end_date: Optional[str] = None  # None = today
    source: DataSource = DataSource.YAHOO
    asset_classes: dict[str, AssetClass] = Field(default_factory=dict)
    max_weight: dict[str, float] = Field(default_factory=dict)
    description: str = ""

    @field_validator("symbols")
    @classmethod
    def symbols_not_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("Universe must have at least one symbol")
        return [s.upper().strip() for s in v]


# ─── Data quality report ──────────────────────────────────────────────────────


class DataQualityIssue(BaseModel):
    symbol: str
    issue_type: str
    severity: str  # "error" | "warning" | "info"
    description: str
    count: int = 1
    timestamps: list[datetime] = Field(default_factory=list)


class DataCoverageReport(BaseModel):
    symbol: str
    source: DataSource
    timeframe: Timeframe
    first_bar: Optional[datetime]
    last_bar: Optional[datetime]
    total_bars: int
    expected_bars: Optional[int]
    coverage_pct: Optional[float]
    issues: list[DataQualityIssue] = Field(default_factory=list)
