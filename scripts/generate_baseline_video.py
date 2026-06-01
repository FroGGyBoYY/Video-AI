"""Generate a local non-ML video preview from a generation plan.

This is a pipeline test, not an AI model. It turns keyframes into simple held
image clips and stitches them, so we can validate timelines, segments, output
paths, and ffmpeg behavior on a budget machine.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a non-ML baseline preview from generation_plan.json.")
    parser.add_argument("plan", help="Path to generation_plan.json")
    parser.add_argument("--output-dir", default=None, help="Output directory; defaults next to the plan.")
    parser.add_argument("--force", action="store_true", help="Regenerate existing segment files.")
    return parser.parse_args()


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required but was not found in PATH", file=sys.stderr)
        return 1
    args = parse_args()
    plan_path = Path(args.plan)
    if not plan_path.is_absolute():
        plan_path = (ROOT / plan_path).resolve()
    data = json.loads(plan_path.read_text(encoding="utf-8"))

    output_dir = Path(args.output_dir) if args.output_dir else plan_path.parent / "baseline_preview"
    if not output_dir.is_absolute():
        output_dir = (ROOT / output_dir).resolve()
    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    segment_paths: list[Path] = []
    for segment in data.get("segments", []):
        output_path = segments_dir / f"{segment['id']}.mp4"
        if args.force or not output_path.exists():
            create_segment(segment, output_path)
        segment_paths.append(output_path)

    final_path = output_dir / "final_baseline.mp4"
    stitch_segments(segment_paths, final_path)
    write_report(data, segment_paths, final_path, output_dir / "baseline_report.md")
    print(f"baseline_video: {final_path}")
    print(f"segments: {len(segment_paths)}")
    return 0


def create_segment(segment: dict[str, Any], output_path: Path) -> None:
    width = int(segment.get("width") or 854)
    height = int(segment.get("height") or 480)
    fps = int(segment.get("fps") or 12)
    duration = max(0.25, float(segment.get("duration_sec") or 0.25))
    image_path = pick_keyframe_image(segment)
    if image_path is None:
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s={width}x{height}:r={fps}:d={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            ffmpeg_arg(output_path),
        ]
    else:
        command = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-t",
            f"{duration:.3f}",
            "-i",
            ffmpeg_arg(image_path),
            "-vf",
            f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,format=yuv420p",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-movflags",
            "+faststart",
            ffmpeg_arg(output_path),
        ]
    subprocess.run(command, cwd=ROOT, check=True)


def pick_keyframe_image(segment: dict[str, Any]) -> Path | None:
    conditioning = segment.get("conditioning") or {}
    for key in ("start_keyframe", "end_keyframe"):
        keyframe = conditioning.get(key)
        if isinstance(keyframe, dict):
            image = keyframe.get("image_path")
            if image:
                path = (ROOT / str(image)).resolve()
                if path.exists():
                    return path
    return None


def stitch_segments(segment_paths: list[Path], final_path: Path) -> None:
    if not segment_paths:
        raise ValueError("No segment paths to stitch")
    concat_path = final_path.parent / "segments.txt"
    concat_path.write_text(
        "".join(f"file '{path.resolve().relative_to(final_path.parent).as_posix()}'\n" for path in segment_paths),
        encoding="utf-8",
    )
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        "segments.txt",
        "-c",
        "copy",
        final_path.name,
    ]
    subprocess.run(command, cwd=final_path.parent, check=True)


def write_report(data: dict[str, Any], segment_paths: list[Path], final_path: Path, report_path: Path) -> None:
    project = data.get("project") or {}
    lines = [
        f"# Baseline Preview: {project.get('name', 'unknown')}",
        "",
        "This preview is generated from keyframes only. It does not use a neural model.",
        "",
        f"- Final video: `{rel(final_path)}`",
        f"- Segments: {len(segment_paths)}",
        f"- Duration: {project.get('duration_sec')}s",
        f"- Size: {project.get('width')}x{project.get('height')}",
        "",
        "## Segment Files",
    ]
    lines.extend(f"- `{rel(path)}`" for path in segment_paths)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ffmpeg_arg(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


if __name__ == "__main__":
    raise SystemExit(main())
