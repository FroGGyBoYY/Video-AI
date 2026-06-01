"""Caption loading placeholder."""

from __future__ import annotations

import csv
from pathlib import Path


def load_caption_csv(path: str | Path) -> list[dict[str, str]]:
    """Load a simple path,caption CSV file."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

