"""Evaluation metric placeholders."""

from __future__ import annotations


def planned_metrics() -> list[str]:
    """Return planned evaluation metrics."""
    return [
        "prompt_adherence",
        "keyframe_adherence",
        "subject_consistency",
        "motion_smoothness",
        "temporal_flicker",
    ]

