"""Video stitching placeholder."""

from __future__ import annotations

from pathlib import Path


class VideoStitcher:
    """Future ffmpeg/moviepy stitching boundary."""

    def stitch(self, segment_paths: list[Path], output_path: str | Path) -> Path:
        raise NotImplementedError("Video stitching is not implemented in the MVP")

