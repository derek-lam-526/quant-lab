"""Universe management — load, validate, and persist universe configs."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from quantlab.qdata.schemas import UniverseConfig

logger = logging.getLogger(__name__)

_UNIVERSE_DIR = Path("configs/universes")


def load_universe(name: str, config_dir: Path = _UNIVERSE_DIR) -> UniverseConfig:
    """Load a universe from a YAML config file by name."""
    path = config_dir / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Universe config not found: {path}")

    with open(path) as f:
        data = yaml.safe_load(f)

    return UniverseConfig(**data)


def list_universes(config_dir: Path = _UNIVERSE_DIR) -> list[str]:
    """List all available universe names."""
    if not config_dir.exists():
        return []
    return [p.stem for p in sorted(config_dir.glob("*.yaml"))]


def save_universe(universe: UniverseConfig, config_dir: Path = _UNIVERSE_DIR) -> Path:
    """Save a universe config to YAML."""
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / f"{universe.name}.yaml"

    with open(path, "w") as f:
        yaml.dump(universe.model_dump(), f, default_flow_style=False, sort_keys=False)

    logger.info(f"[Universe] Saved universe '{universe.name}' to {path}")
    return path
