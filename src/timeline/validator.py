"""Validation rules for timeline specs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .schema import TimelineSpec


@dataclass(slots=True)
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


class TimelineValidator:
    """Validate structural and scheduling constraints."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root or ".").resolve()

    def validate(self, timeline: TimelineSpec) -> ValidationResult:
        result = ValidationResult()
        project = timeline.project

        if project.duration_sec <= 0:
            result.errors.append("project.duration_sec must be greater than 0")
        if project.fps <= 0:
            result.errors.append("project.fps must be greater than 0")
        if project.width <= 0 or project.height <= 0:
            result.errors.append("project.width and project.height must be greater than 0")
        if not timeline.global_prompt:
            result.warnings.append("global_prompt is empty")
        if not timeline.keyframes:
            result.warnings.append("timeline has no keyframes; planner will create one text-only segment")

        seen: set[str] = set()
        sorted_keyframes = sorted(timeline.keyframes, key=lambda item: item.start_sec)
        for keyframe in sorted_keyframes:
            if not keyframe.id:
                result.errors.append("keyframe id cannot be empty")
            if keyframe.id in seen:
                result.errors.append(f"duplicate keyframe id: {keyframe.id}")
            seen.add(keyframe.id)
            if keyframe.start_sec < 0:
                result.errors.append(f"{keyframe.id}: start_sec cannot be negative")
            if keyframe.end_sec < keyframe.start_sec:
                result.errors.append(f"{keyframe.id}: end_sec must be >= start_sec")
            if keyframe.end_sec > project.duration_sec:
                result.warnings.append(f"{keyframe.id}: keyframe extends beyond project duration")
            if keyframe.strength < 0 or keyframe.strength > 1:
                result.warnings.append(f"{keyframe.id}: strength should usually be between 0 and 1")
            if keyframe.image_path:
                image_path = self._resolve_path(keyframe.image_path, timeline)
                if not image_path.exists():
                    result.warnings.append(f"{keyframe.id}: image file does not exist: {keyframe.image_path}")
            else:
                result.warnings.append(f"{keyframe.id}: image_path is empty")

        for previous, current in zip(sorted_keyframes, sorted_keyframes[1:]):
            if current.start_sec < previous.end_sec:
                result.warnings.append(
                    f"keyframes overlap: {previous.id} ends at {previous.end_sec}, "
                    f"{current.id} starts at {current.start_sec}"
                )
            elif current.start_sec > previous.end_sec:
                result.warnings.append(
                    f"gap between keyframes: {previous.id} ends at {previous.end_sec}, "
                    f"{current.id} starts at {current.start_sec}"
                )

        return result

    def _resolve_path(self, value: str, timeline: TimelineSpec) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        if timeline.source_path is not None:
            return (timeline.source_path.parent / path).resolve()
        return (self.project_root / path).resolve()

