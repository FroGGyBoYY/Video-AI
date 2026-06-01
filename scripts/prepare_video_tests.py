"""Prepare short clips, keyframes, manifests, and timeline configs from videos."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a small video/keyframe test dataset.")
    parser.add_argument("--manifest", default="data/manifests/commons_raw.jsonl", help="Input raw JSONL manifest.")
    parser.add_argument("--output-manifest", default="data/manifests/video_tests.jsonl", help="Prepared JSONL manifest.")
    parser.add_argument("--clip-dir", default="data/clips/commons_test", help="Prepared MP4 clip directory.")
    parser.add_argument("--keyframe-dir", default="data/keyframes/commons_test", help="Extracted keyframe directory.")
    parser.add_argument("--timeline-dir", default="configs/inference/generated_tests", help="Generated timelines.")
    parser.add_argument("--max-items", type=int, default=6, help="Maximum raw videos to prepare.")
    parser.add_argument("--clip-duration", type=float, default=6.0, help="Clip duration in seconds.")
    parser.add_argument("--fps", type=int, default=12, help="Prepared clip FPS.")
    parser.add_argument("--height", type=int, default=480, help="Prepared clip height.")
    parser.add_argument("--width", type=int, default=854, help="Timeline width hint.")
    parser.add_argument("--min-source-duration", type=float, default=1.0, help="Skip near-still videos.")
    parser.add_argument(
        "--segments-per-video",
        type=int,
        default=1,
        help="Number of evenly spaced clips to extract from each source video.",
    )
    parser.add_argument("--force", action="store_true", help="Recreate clips and keyframes.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_tool("ffmpeg")
    require_tool("ffprobe")

    raw_manifest = (ROOT / args.manifest).resolve()
    if not raw_manifest.exists():
        print(f"Missing manifest: {raw_manifest}")
        return 1

    clip_dir = (ROOT / args.clip_dir).resolve()
    keyframe_dir = (ROOT / args.keyframe_dir).resolve()
    timeline_dir = (ROOT / args.timeline_dir).resolve()
    output_manifest = (ROOT / args.output_manifest).resolve()
    for directory in (clip_dir, keyframe_dir, timeline_dir, output_manifest.parent):
        directory.mkdir(parents=True, exist_ok=True)

    raw_items = load_jsonl(raw_manifest)[: args.max_items]
    prepared_items: list[dict[str, Any]] = []
    for index, item in enumerate(raw_items, start=1):
        local_path = (ROOT / str(item.get("local_path", ""))).resolve()
        if not local_path.exists():
            print(f"Skipping missing file: {local_path}")
            continue

        source_duration = probe_duration(local_path) or float(item.get("duration_sec") or 0.0)
        if source_duration < args.min_source_duration:
            print(f"Skipping too-short source ({source_duration:.3f}s): {local_path.name}")
            continue

        base_id = compact_id(index, str(item.get("id") or "sample"))
        starts = segment_starts(source_duration, args.clip_duration, args.segments_per_video)
        for segment_index, start_sec in enumerate(starts, start=1):
            sample_id = base_id if len(starts) == 1 else f"{base_id}_seg{segment_index:02d}"
            clip_path = clip_dir / f"{sample_id}.mp4"
            sample_keyframe_dir = keyframe_dir / sample_id
            sample_keyframe_dir.mkdir(parents=True, exist_ok=True)

            if args.force or not clip_path.exists():
                try:
                    make_clip(local_path, clip_path, start_sec, args.clip_duration, args.fps, args.width, args.height)
                except subprocess.CalledProcessError:
                    print(f"Skipping untranscodable source segment: {local_path.name} @ {start_sec:.2f}s")
                    if clip_path.exists():
                        clip_path.unlink()
                    continue

            duration = probe_duration(clip_path) or args.clip_duration
            if not has_video_stream(clip_path) or duration < args.min_source_duration:
                print(f"Skipping unusable prepared clip: {clip_path.name}")
                if clip_path.exists():
                    clip_path.unlink()
                continue
            try:
                keyframes = extract_keyframes(clip_path, sample_keyframe_dir, sample_id, duration, args.force)
            except subprocess.CalledProcessError:
                print(f"Skipping clip with keyframe extraction failure: {clip_path.name}")
                continue
            timeline_path = timeline_dir / f"{sample_id}.yaml"
            segment_item = dict(item)
            segment_item["source_start_sec"] = round(start_sec, 3)
            write_timeline(timeline_path, segment_item, keyframes, duration, args.fps, args.width, args.height)

            prepared = {
                "id": sample_id,
                "source": segment_item,
                "clip_path": rel(clip_path),
                "timeline_path": rel(timeline_path),
                "duration_sec": round(duration, 3),
                "source_start_sec": round(start_sec, 3),
                "fps": args.fps,
                "width": args.width,
                "height": args.height,
                "keyframes": keyframes,
            }
            prepared_items.append(prepared)
            print(f"Prepared {sample_id}: {clip_path.name}, {len(keyframes)} keyframes")

    write_jsonl(output_manifest, prepared_items)
    print(f"Prepared manifest: {output_manifest}")
    print(f"Prepared items: {len(prepared_items)}")
    return 0 if prepared_items else 1


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"{name} is required but was not found in PATH")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")


def segment_starts(source_duration: float, clip_duration: float, segments_per_video: int) -> list[float]:
    count = max(1, segments_per_video)
    max_start = max(0.0, source_duration - clip_duration)
    if count == 1 or max_start <= 0:
        return [0.0]
    return [round(max_start * index / (count - 1), 3) for index in range(count)]


def make_clip(
    input_path: Path,
    output_path: Path,
    start_sec: float,
    duration: float,
    fps: int,
    width: int,
    height: int,
) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        ffmpeg_arg(input_path),
        "-t",
        str(duration),
        "-vf",
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        ffmpeg_arg(output_path),
    ]
    subprocess.run(command, check=True, cwd=ROOT)


def probe_duration(path: Path) -> float | None:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        ffmpeg_arg(path),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True, cwd=ROOT)
    try:
        value = float(result.stdout.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def has_video_stream(path: Path) -> bool:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_type",
        "-of",
        "csv=p=0",
        ffmpeg_arg(path),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True, cwd=ROOT)
    return "video" in result.stdout.lower()


def extract_keyframes(
    clip_path: Path,
    output_dir: Path,
    sample_id: str,
    duration: float,
    force: bool,
) -> list[dict[str, Any]]:
    positions = [
        ("start", 0.0),
        ("middle", max(0.0, duration / 2.0)),
        ("end", max(0.0, duration - 0.15)),
    ]
    keyframes: list[dict[str, Any]] = []
    for label, second in positions:
        frame_path = output_dir / f"{sample_id}_{label}.jpg"
        if force or not frame_path.exists():
            command = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{second:.3f}",
                "-i",
                ffmpeg_arg(clip_path),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                ffmpeg_arg(frame_path),
            ]
            subprocess.run(command, check=True, cwd=ROOT)
        keyframes.append(
            {
                "id": f"{sample_id}_{label}",
                "label": label,
                "time_sec": round(second, 3),
                "image_path": rel(frame_path),
            }
        )
    return keyframes


def write_timeline(
    path: Path,
    item: dict[str, Any],
    keyframes: list[dict[str, Any]],
    duration: float,
    fps: int,
    width: int,
    height: int,
) -> None:
    project_name = path.stem
    caption = clean_yaml_text(str(item.get("caption") or item.get("title") or ""))
    negative_prompt = (
        "flickering, broken anatomy, unstable background, duplicate limbs, low quality, "
        "watermark, unreadable text"
    )
    lines = [
        "project:",
        f"  name: {project_name}",
        f"  duration_sec: {duration:.3f}",
        f"  fps: {fps}",
        f"  width: {width}",
        f"  height: {height}",
        "",
        "global_prompt: >",
        f"  {caption}",
        "",
        "negative_prompt: >",
        f"  {negative_prompt}",
        "",
        "keyframes:",
    ]
    for idx, frame in enumerate(keyframes):
        start = frame["time_sec"]
        end = min(duration, start + 0.4)
        prompt = keyframe_prompt(caption, frame["label"])
        lines.extend(
            [
                f"  - id: kf_{idx + 1:03d}",
                f"    image_path: {frame['image_path']}",
                f"    start_sec: {start:.3f}",
                f"    end_sec: {end:.3f}",
                f"    prompt: {prompt}",
                "    strength: 0.85",
                "    lock_subject: true",
                "",
            ]
        )
    lines.extend(
        [
            "generation:",
            "  mode: multi_keyframe",
            "  base_model: wan_adapter",
            "  seed: 1000",
            "  guidance_scale: 6.0",
            "  motion_strength: 0.55",
            "  transition_smoothness: 0.75",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def keyframe_prompt(caption: str, label: str) -> str:
    prefix = {
        "start": "opening frame",
        "middle": "middle motion frame",
        "end": "ending frame",
    }.get(label, "keyframe")
    base = caption[:160].rstrip(" ,.;")
    return clean_yaml_text(f"{prefix}, {base}")


def clean_yaml_text(value: str) -> str:
    value = value.replace("\r", " ").replace("\n", " ")
    value = " ".join(value.split())
    return value.replace(":", "-")


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def compact_id(index: int, value: str) -> str:
    safe = "".join(char if char.isalnum() else "_" for char in value)
    safe = "_".join(part for part in safe.split("_") if part)
    return f"commons_{index:03d}_{safe[:48] or 'sample'}"


def ffmpeg_arg(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
