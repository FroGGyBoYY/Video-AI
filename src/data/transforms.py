"""Transform placeholders for future video preprocessing."""

from __future__ import annotations


def normalize_resolution(width: int, height: int, multiple: int = 16) -> tuple[int, int]:
    """Snap width and height down to a model-friendly multiple."""
    return width - width % multiple, height - height % multiple

