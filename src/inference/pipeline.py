"""MVP timeline pipeline that produces generation plans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.models.base import BaseTimelinePipeline
from src.models.conditioning import PlanConditioningBuilder
from src.timeline.parser import load_timeline
from src.timeline.schema import GenerationPlan, SegmentPlan, TimelineSpec
from src.timeline.segmenter import SegmentPlanner
from src.timeline.validator import TimelineValidator


class TimelinePlanningPipeline(BaseTimelinePipeline):
    """Parse, validate, segment, and export a generation plan."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root or ".").resolve()
        self.validator = TimelineValidator(self.project_root)
        self.segmenter = SegmentPlanner()
        self.conditioning_builder = PlanConditioningBuilder()

    def parse_timeline(self, path: str | Path) -> TimelineSpec:
        return load_timeline(path)

    def split_into_segments(self, timeline: TimelineSpec) -> GenerationPlan:
        validation = self.validator.validate(timeline)
        return self.segmenter.create_plan(timeline, validation)

    def build_conditions(self, segment: SegmentPlan) -> dict[str, Any]:
        return self.conditioning_builder.build(segment)

    def generate_segments(self, plan: GenerationPlan, output_dir: str | Path) -> list[Path]:
        raise NotImplementedError("The MVP only plans generation; adapters run in a later step")

    def stitch_segments(self, segment_paths: list[Path], output_path: str | Path) -> Path:
        raise NotImplementedError("Stitching is intentionally out of scope for the MVP")

    def export_video(self, path: str | Path) -> Path:
        raise NotImplementedError("Video export is intentionally out of scope for the MVP")

    def write_plan(self, plan: GenerationPlan, output_dir: str | Path) -> tuple[Path, Path]:
        """Write generation_plan.json and report.md."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        plan_path = out_dir / "generation_plan.json"
        report_path = out_dir / "report.md"
        plan_path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
        report_path.write_text(self.render_report(plan), encoding="utf-8")
        return plan_path, report_path

    @staticmethod
    def render_report(plan: GenerationPlan) -> str:
        """Render a concise markdown report for the generation plan."""
        lines = [
            f"# Generation Report: {plan.project.name}",
            "",
            "## Project",
            f"- Duration: {plan.project.duration_sec}s",
            f"- FPS: {plan.project.fps}",
            f"- Size: {plan.project.width}x{plan.project.height}",
            f"- Base model: {plan.generation.base_model}",
            "",
            "## Segments",
        ]
        for segment in plan.segments:
            lines.extend(
                [
                    f"- {segment.id}: {segment.start_sec}s -> {segment.end_sec}s",
                    f"  - Keyframes: {segment.start_keyframe_id} -> {segment.end_keyframe_id}",
                    f"  - Seed: {segment.seed}",
                ]
            )
            for warning in segment.warnings:
                lines.append(f"  - Warning: {warning}")
        if plan.warnings:
            lines.extend(["", "## Warnings"])
            lines.extend(f"- {warning}" for warning in plan.warnings)
        if plan.errors:
            lines.extend(["", "## Errors"])
            lines.extend(f"- {error}" for error in plan.errors)
        return "\n".join(lines) + "\n"

