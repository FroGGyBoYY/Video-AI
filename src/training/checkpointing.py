"""Checkpointing placeholders."""

from __future__ import annotations

from pathlib import Path


def checkpoint_path(root: str | Path, step: int) -> Path:
    """Return a standard checkpoint path."""
    return Path(root) / f"step_{step:09d}"

