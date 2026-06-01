"""Dry-run adapter for Wan2.2 CLI generation."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from src.adapters.base import BaseModelAdapter
from src.core.registry import ADAPTERS
from src.timeline.schema import SegmentPlan


@dataclass(slots=True)
class WanAdapterConfig:
    repo_path: str = "external_repos/Wan2.2"
    checkpoint_dir: str = "checkpoints/Wan2.2-TI2V-5B"
    task: str = "ti2v-5B"
    python_executable: str = sys.executable
    sample_solver: str = "unipc"
    sample_steps: int = 50
    sample_shift: float = 5.0
    guidance_scale: float | None = None
    offload_model: bool = True


@ADAPTERS.register("wan_adapter")
class WanAdapter(BaseModelAdapter):
    """Adapter that forms Wan2.2 generate.py commands without importing Wan code."""

    def __init__(self, config: WanAdapterConfig | None = None) -> None:
        self.config = config or WanAdapterConfig()

    def build_command(self, segment: SegmentPlan, output_path: str | Path) -> list[str]:
        repo_path = Path(self.config.repo_path)
        generate_py = repo_path / "generate.py"
        size = f"{segment.width}*{self._wan_height(segment.height)}"
        frame_num = self._frame_count(segment.duration_sec, segment.fps)
        image_path = self._conditioning_image(segment)
        guide_scale = self.config.guidance_scale
        if guide_scale is None:
            guide_scale = float(segment.conditioning.get("guidance_scale", 0) or 0) or 5.0

        command = [
            self.config.python_executable,
            str(generate_py),
            "--task",
            self.config.task,
            "--size",
            size,
            "--ckpt_dir",
            self.config.checkpoint_dir,
            "--prompt",
            segment.prompt,
            "--save_file",
            str(output_path),
            "--frame_num",
            str(frame_num),
            "--sample_solver",
            self.config.sample_solver,
            "--sample_steps",
            str(self.config.sample_steps),
            "--sample_shift",
            str(self.config.sample_shift),
            "--sample_guide_scale",
            str(guide_scale),
            "--base_seed",
            str(segment.seed if segment.seed is not None else -1),
            "--offload_model",
            str(self.config.offload_model).lower(),
        ]
        if segment.negative_prompt:
            command.extend(["--prompt_extend_target_lang", "en"])
        if image_path is not None:
            command.extend(["--image", image_path])
        return command

    def generate_segment(self, segment: SegmentPlan, output_dir: str | Path, dry_run: bool = True) -> Path:
        output_path = Path(output_dir) / f"{segment.id}.mp4"
        command = self.build_command(segment, output_path)
        if dry_run:
            return output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
        return output_path

    @staticmethod
    def command_to_string(command: list[str]) -> str:
        """Render a command for logs and dry-run output."""
        return " ".join(_quote(part) for part in command)

    @staticmethod
    def _conditioning_image(segment: SegmentPlan) -> str | None:
        start = segment.conditioning.get("start_keyframe")
        end = segment.conditioning.get("end_keyframe")
        keyframe = start or end
        if isinstance(keyframe, dict):
            image_path = keyframe.get("image_path")
            return str(image_path) if image_path else None
        return None

    @staticmethod
    def _frame_count(duration_sec: float, fps: int) -> int:
        raw = max(1, round(duration_sec * fps))
        remainder = (raw - 1) % 4
        if remainder:
            raw += 4 - remainder
        return raw

    @staticmethod
    def _wan_height(height: int) -> int:
        return height - (height % 16)


def _quote(value: str) -> str:
    if not value:
        return '""'
    if any(char.isspace() for char in value) or '"' in value:
        return '"' + value.replace('"', '\\"') + '"'
    return value

