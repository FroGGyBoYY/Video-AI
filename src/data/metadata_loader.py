"""Metadata loading placeholder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_metadata_json(path: str | Path) -> dict[str, Any]:
    """Load JSON metadata."""
    return json.loads(Path(path).read_text(encoding="utf-8"))

