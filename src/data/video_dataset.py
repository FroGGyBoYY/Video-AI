"""Lightweight dataset objects for manifest-based video training data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class VideoSample:
    path: str
    caption: str
    keyframes: list[dict[str, Any]] | None = None
    source: dict[str, Any] | None = None
    fps: float | None = None
    width: int | None = None
    height: int | None = None
    frames: int | None = None


class VideoDataset:
    """Lightweight placeholder for future training data loading."""

    def __init__(self, samples: list[VideoSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> VideoSample:
        return self.samples[index]

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "VideoDataset":
        samples: list[VideoSample] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            samples.append(
                VideoSample(
                    path=str(item.get("clip_path", item.get("path", ""))),
                    caption=str(item.get("caption", "")),
                    keyframes=item.get("keyframes"),
                    source=item.get("source"),
                    fps=item.get("fps"),
                    width=item.get("width"),
                    height=item.get("height"),
                    frames=item.get("frames"),
                )
            )
        return cls(samples)
