"""Small config helpers for the architecture lab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when a config file cannot be parsed."""


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON config file."""
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Top-level config must be a mapping: {config_path}")
    return data


def ensure_mapping(value: Any, name: str) -> dict[str, Any]:
    """Return value as a mapping or raise a readable error."""
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be a mapping")
    return value

