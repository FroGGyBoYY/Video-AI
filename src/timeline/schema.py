"""Dataclasses for the multi-keyframe timeline format."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(value)


def _int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    return int(value)


def _bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class ProjectSpec:
    name: str
    duration_sec: float
    fps: int
    width: int
    height: int

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "ProjectSpec":
        return cls(
            name=str(data.get("name", "untitled")),
            duration_sec=_float(data.get("duration_sec")),
            fps=_int(data.get("fps"), 24),
            width=_int(data.get("width"), 1280),
            height=_int(data.get("height"), 720),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "duration_sec": self.duration_sec,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
        }


@dataclass(slots=True)
class KeyframeSpec:
    id: str
    image_path: str
    start_sec: float
    end_sec: float
    prompt: str = ""
    strength: float = 1.0
    lock_subject: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "KeyframeSpec":
        known = {
            "id",
            "image_path",
            "start_sec",
            "end_sec",
            "prompt",
            "strength",
            "lock_subject",
        }
        return cls(
            id=str(data.get("id", "")),
            image_path=str(data.get("image_path", "")),
            start_sec=_float(data.get("start_sec")),
            end_sec=_float(data.get("end_sec")),
            prompt=str(data.get("prompt", "")),
            strength=_float(data.get("strength"), 1.0),
            lock_subject=_bool(data.get("lock_subject"), False),
            metadata={k: v for k, v in data.items() if k not in known},
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "image_path": self.image_path,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "prompt": self.prompt,
            "strength": self.strength,
            "lock_subject": self.lock_subject,
        }
        data.update(self.metadata)
        return data


@dataclass(slots=True)
class GenerationSpec:
    mode: str = "multi_keyframe"
    base_model: str = "wan_adapter"
    seed: int | None = None
    guidance_scale: float = 6.0
    motion_strength: float = 0.7
    transition_smoothness: float = 0.8
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "GenerationSpec":
        known = {
            "mode",
            "base_model",
            "seed",
            "guidance_scale",
            "motion_strength",
            "transition_smoothness",
        }
        seed_value = data.get("seed")
        return cls(
            mode=str(data.get("mode", "multi_keyframe")),
            base_model=str(data.get("base_model", "wan_adapter")),
            seed=None if seed_value in (None, "") else int(seed_value),
            guidance_scale=_float(data.get("guidance_scale"), 6.0),
            motion_strength=_float(data.get("motion_strength"), 0.7),
            transition_smoothness=_float(data.get("transition_smoothness"), 0.8),
            metadata={k: v for k, v in data.items() if k not in known},
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "mode": self.mode,
            "base_model": self.base_model,
            "seed": self.seed,
            "guidance_scale": self.guidance_scale,
            "motion_strength": self.motion_strength,
            "transition_smoothness": self.transition_smoothness,
        }
        data.update(self.metadata)
        return data


@dataclass(slots=True)
class TimelineSpec:
    project: ProjectSpec
    global_prompt: str
    negative_prompt: str
    keyframes: list[KeyframeSpec]
    generation: GenerationSpec
    source_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: dict[str, Any], source_path: Path | None = None) -> "TimelineSpec":
        project_data = data.get("project", {})
        generation_data = data.get("generation", {})
        keyframes_data = data.get("keyframes", [])
        if not isinstance(project_data, dict):
            raise ValueError("project must be a mapping")
        if not isinstance(generation_data, dict):
            raise ValueError("generation must be a mapping")
        if not isinstance(keyframes_data, list):
            raise ValueError("keyframes must be a list")

        known = {
            "project",
            "global_prompt",
            "negative_prompt",
            "keyframes",
            "generation",
        }
        return cls(
            project=ProjectSpec.from_mapping(project_data),
            global_prompt=str(data.get("global_prompt", "")),
            negative_prompt=str(data.get("negative_prompt", "")),
            keyframes=[KeyframeSpec.from_mapping(item) for item in keyframes_data],
            generation=GenerationSpec.from_mapping(generation_data),
            source_path=source_path,
            metadata={k: v for k, v in data.items() if k not in known},
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "project": self.project.to_dict(),
            "global_prompt": self.global_prompt,
            "negative_prompt": self.negative_prompt,
            "keyframes": [item.to_dict() for item in self.keyframes],
            "generation": self.generation.to_dict(),
        }
        data.update(self.metadata)
        return data


@dataclass(slots=True)
class SegmentPlan:
    id: str
    index: int
    start_sec: float
    end_sec: float
    start_keyframe_id: str | None
    end_keyframe_id: str | None
    prompt: str
    negative_prompt: str
    width: int
    height: int
    fps: int
    seed: int | None
    conditioning: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "index": self.index,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "duration_sec": self.duration_sec,
            "start_keyframe_id": self.start_keyframe_id,
            "end_keyframe_id": self.end_keyframe_id,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "seed": self.seed,
            "conditioning": self.conditioning,
            "warnings": self.warnings,
        }


@dataclass(slots=True)
class GenerationPlan:
    project: ProjectSpec
    generation: GenerationSpec
    segments: list[SegmentPlan]
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": self.project.to_dict(),
            "generation": self.generation.to_dict(),
            "segments": [segment.to_dict() for segment in self.segments],
            "warnings": self.warnings,
            "errors": self.errors,
        }

