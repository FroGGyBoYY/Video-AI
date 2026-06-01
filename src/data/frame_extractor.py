"""Frame extraction placeholder."""

from __future__ import annotations


class FrameExtractor:
    """Future boundary for decord/pyav/opencv frame loading."""

    def extract(self, video_path: str, indices: list[int]) -> list[object]:
        raise NotImplementedError("Frame extraction is not implemented in the MVP")

