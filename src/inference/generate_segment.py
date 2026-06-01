"""Segment generation placeholder."""

from __future__ import annotations

from pathlib import Path

from src.adapters.base import BaseModelAdapter
from src.timeline.schema import SegmentPlan


def generate_segment(adapter: BaseModelAdapter, segment: SegmentPlan, output_dir: str | Path, dry_run: bool = True) -> Path:
    """Generate or dry-run one segment through an adapter."""
    return adapter.generate_segment(segment, output_dir, dry_run=dry_run)

