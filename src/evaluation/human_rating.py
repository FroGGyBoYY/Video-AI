"""Schemas for human preference feedback on generated videos."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class HumanRating:
    prompt_adherence: int
    keyframe_adherence: int
    motion_smoothness: int
    notes: str = ""


@dataclass(slots=True)
class VideoPreferenceRating:
    """One human judgment over several candidate videos for the same prompt."""

    prompt: str
    winner: str
    ranking: list[dict[str, int | str]]
    tags: dict[str, list[str]] = field(default_factory=dict)
    scores: dict[str, int] = field(default_factory=dict)
    notes: str = ""
