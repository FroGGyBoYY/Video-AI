"""Postprocessing placeholder."""

from __future__ import annotations


def planned_postprocess_steps() -> list[str]:
    """Return planned postprocess operations."""
    return ["transition_smoothing", "stitching", "optional_upscale", "export"]

