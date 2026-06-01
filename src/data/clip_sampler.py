"""Clip sampling placeholder."""

from __future__ import annotations


def sample_clip_indices(total_frames: int, num_frames: int, stride: int = 1) -> list[int]:
    """Return deterministic frame indices for an MVP clip."""
    if total_frames <= 0 or num_frames <= 0:
        return []
    return [min(index * stride, total_frames - 1) for index in range(num_frames)]

