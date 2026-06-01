"""Adapter interfaces for external video generators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.timeline.schema import SegmentPlan


class BaseModelAdapter(ABC):
    """External model adapter boundary."""

    @abstractmethod
    def build_command(self, segment: SegmentPlan, output_path: str | Path) -> list[str]:
        """Build an executable command for a segment."""

    @abstractmethod
    def generate_segment(self, segment: SegmentPlan, output_dir: str | Path, dry_run: bool = True) -> Path:
        """Generate or dry-run one segment."""

