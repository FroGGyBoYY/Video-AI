"""Segment planning for multi-keyframe generation."""

from __future__ import annotations

from .schema import GenerationPlan, KeyframeSpec, SegmentPlan, TimelineSpec
from .validator import ValidationResult


class SegmentPlanner:
    """Turn a validated timeline into generation segments."""

    def create_plan(
        self,
        timeline: TimelineSpec,
        validation: ValidationResult | None = None,
    ) -> GenerationPlan:
        warnings = list(validation.warnings if validation else [])
        errors = list(validation.errors if validation else [])
        if errors:
            return GenerationPlan(timeline.project, timeline.generation, [], warnings, errors)

        keyframes = sorted(timeline.keyframes, key=lambda item: item.start_sec)
        if not keyframes:
            segment = self._make_segment(timeline, 0, 0.0, timeline.project.duration_sec, None, None)
            return GenerationPlan(timeline.project, timeline.generation, [segment], warnings, errors)

        segments: list[SegmentPlan] = []
        if keyframes[0].start_sec > 0:
            segments.append(
                self._make_segment(timeline, len(segments), 0.0, keyframes[0].start_sec, None, keyframes[0])
            )

        for current, next_keyframe in zip(keyframes, keyframes[1:]):
            segments.append(
                self._make_segment(
                    timeline,
                    len(segments),
                    current.start_sec,
                    next_keyframe.start_sec,
                    current,
                    next_keyframe,
                )
            )

        last = keyframes[-1]
        if last.start_sec < timeline.project.duration_sec:
            segments.append(
                self._make_segment(
                    timeline,
                    len(segments),
                    last.start_sec,
                    timeline.project.duration_sec,
                    last,
                    None,
                )
            )

        return GenerationPlan(timeline.project, timeline.generation, segments, warnings, errors)

    def _make_segment(
        self,
        timeline: TimelineSpec,
        index: int,
        start_sec: float,
        end_sec: float,
        start_keyframe: KeyframeSpec | None,
        end_keyframe: KeyframeSpec | None,
    ) -> SegmentPlan:
        prompts = [timeline.global_prompt]
        if start_keyframe and start_keyframe.prompt:
            prompts.append(start_keyframe.prompt)
        if end_keyframe and end_keyframe.prompt:
            prompts.append(end_keyframe.prompt)

        conditioning = {
            "mode": timeline.generation.mode,
            "base_model": timeline.generation.base_model,
            "guidance_scale": timeline.generation.guidance_scale,
            "motion_strength": timeline.generation.motion_strength,
            "transition_smoothness": timeline.generation.transition_smoothness,
            "start_keyframe": start_keyframe.to_dict() if start_keyframe else None,
            "end_keyframe": end_keyframe.to_dict() if end_keyframe else None,
        }
        seed = None if timeline.generation.seed is None else timeline.generation.seed + index
        segment_warnings: list[str] = []
        if end_sec <= start_sec:
            segment_warnings.append("segment duration is zero or negative")

        return SegmentPlan(
            id=f"seg_{index + 1:03d}",
            index=index,
            start_sec=round(start_sec, 3),
            end_sec=round(end_sec, 3),
            start_keyframe_id=start_keyframe.id if start_keyframe else None,
            end_keyframe_id=end_keyframe.id if end_keyframe else None,
            prompt="; ".join(prompt for prompt in prompts if prompt),
            negative_prompt=timeline.negative_prompt,
            width=timeline.project.width,
            height=timeline.project.height,
            fps=timeline.project.fps,
            seed=seed,
            conditioning=conditioning,
            warnings=segment_warnings,
        )
