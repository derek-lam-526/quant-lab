"""Global settings loaded from environment / .env file."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # Alpaca
    alpaca_api_key: str = Field(default="", alias="ALPACA_API_KEY")
    alpaca_secret_key: str = Field(default="", alias="ALPACA_SECRET_KEY")
    alpaca_feed: str = Field(default="iex", alias="ALPACA_FEED")

    # Paths
    data_dir: Path = Field(default=Path("./data"), alias="QUANTLAB_DATA_DIR")
    runs_dir: Path = Field(default=Path("./runs"), alias="QUANTLAB_RUNS_DIR")
    log_level: str = Field(default="INFO", alias="QUANTLAB_LOG_LEVEL")

    # Derived paths (not from env)
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def portfolio_runs_dir(self) -> Path:
        return self.runs_dir / "portfolio"

    @property
    def trading_runs_dir(self) -> Path:
        return self.runs_dir / "trading"

    @property
    def factor_runs_dir(self) -> Path:
        return self.runs_dir / "factor"

    @property
    def alpha_runs_dir(self) -> Path:
        return self.runs_dir / "alpha"

    def ensure_dirs(self) -> None:
        """Create all data directories if they don't exist."""
        for path in [
            self.data_dir,
            self.raw_dir / "yahoo",
            self.raw_dir / "alpaca",
            self.bronze_dir / "bars",
            self.silver_dir / "bars_clean",
            self.silver_dir / "returns",
            self.silver_dir / "adjusted_prices",
            self.gold_dir / "features",
            self.gold_dir / "signals",
            self.runs_dir,
            self.portfolio_runs_dir,
            self.trading_runs_dir,
            self.factor_runs_dir,
            self.alpha_runs_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)


# Singleton — import and use everywhere
settings = Settings()
