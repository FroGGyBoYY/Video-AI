"""Export our multi-keyframe manifests into external training repo formats."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export training manifests for VideoTuna/Open-Sora.")
    parser.add_argument("--train", default="data/manifests/train_multikeyframe.jsonl")
    parser.add_argument("--val", default="data/manifests/val_multikeyframe.jsonl")
    parser.add_argument("--output-dir", default="data/exports")
    parser.add_argument("--path-mode", choices=["relative", "absolute"], default="relative")
    parser.add_argument("--report", default="outputs/training_format_exports.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = (ROOT / args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    train_items = load_jsonl(ROOT / args.train)
    val_items = load_jsonl(ROOT / args.val)

    exports = []
    for split, items in (("train", train_items), ("val", val_items)):
        videotuna_path = output_dir / "videotuna" / f"{split}.csv"
        opensora_path = output_dir / "opensora" / f"{split}.csv"
        native_path = output_dir / "multikeyframe" / f"{split}.jsonl"
        for path in (videotuna_path.parent, opensora_path.parent, native_path.parent):
            path.mkdir(parents=True, exist_ok=True)

        write_videotuna_csv(videotuna_path, items, args.path_mode)
        write_opensora_csv(opensora_path, items, args.path_mode)
        write_jsonl(native_path, items)
        exports.extend([videotuna_path, opensora_path, native_path])

    report_path.write_text(render_report(train_items, val_items, exports), encoding="utf-8")
    print(f"report: {report_path}")
    for path in exports:
        print(f"export: {path}")
    return 0


def write_videotuna_csv(path: Path, items: list[dict[str, Any]], path_mode: str) -> None:
    fieldnames = [
        "path",
        "caption",
        "fps",
        "frames",
        "height",
        "width",
        "keyframe_start",
        "keyframe_middle",
        "keyframe_end",
        "source_license",
        "source_url",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            meta = probe_video(ROOT / str(item["clip_path"]))
            keyframes = item.get("keyframes") or []
            writer.writerow(
                {
                    "path": format_path(item["clip_path"], path_mode),
                    "caption": item.get("caption", ""),
                    "fps": item.get("fps") or meta.get("fps") or "",
                    "frames": meta.get("frames") or estimated_frames(item),
                    "height": item.get("height") or meta.get("height") or "",
                    "width": item.get("width") or meta.get("width") or "",
                    "keyframe_start": keyframe_path(keyframes, "start", path_mode),
                    "keyframe_middle": keyframe_path(keyframes, "middle", path_mode),
                    "keyframe_end": keyframe_path(keyframes, "end", path_mode),
                    "source_license": (item.get("source") or {}).get("license", ""),
                    "source_url": (item.get("source") or {}).get("source_url", ""),
                }
            )


def write_opensora_csv(path: Path, items: list[dict[str, Any]], path_mode: str) -> None:
    fieldnames = [
        "path",
        "text",
        "fps",
        "num_frames",
        "height",
        "width",
        "aspect_ratio",
        "resolution",
        "ref",
        "name",
        "neg",
        "source_license",
        "source_url",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in items:
            meta = probe_video(ROOT / str(item["clip_path"]))
            height = int(item.get("height") or meta.get("height") or 480)
            width = int(item.get("width") or meta.get("width") or 854)
            keyframes = item.get("keyframes") or []
            ref = ";".join(format_path(frame["image_path"], path_mode) for frame in keyframes if frame.get("image_path"))
            writer.writerow(
                {
                    "path": format_path(item["clip_path"], path_mode),
                    "text": item.get("caption", ""),
                    "fps": item.get("fps") or meta.get("fps") or "",
                    "num_frames": meta.get("frames") or estimated_frames(item),
                    "height": height,
                    "width": width,
                    "aspect_ratio": round(width / height, 6) if height else "",
                    "resolution": f"{height}p",
                    "ref": ref,
                    "name": item.get("id", ""),
                    "neg": item.get("negative_prompt", ""),
                    "source_license": (item.get("source") or {}).get("license", ""),
                    "source_url": (item.get("source") or {}).get("source_url", ""),
                }
            )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of",
        "json",
        ffmpeg_arg(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False, cwd=ROOT)
    if result.returncode != 0:
        return {}
    try:
        data = json.loads(result.stdout)
        stream = (data.get("streams") or [{}])[0]
    except (json.JSONDecodeError, IndexError):
        return {}
    fps = parse_rate(stream.get("avg_frame_rate"))
    frames = stream.get("nb_read_frames")
    return {
        "width": stream.get("width"),
        "height": stream.get("height"),
        "fps": round(fps, 3) if fps else None,
        "frames": int(frames) if str(frames).isdigit() else None,
    }


def parse_rate(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    if "/" in value:
        top, bottom = value.split("/", 1)
        bottom_value = float(bottom)
        return float(top) / bottom_value if bottom_value else None
    return float(value)


def estimated_frames(item: dict[str, Any]) -> int:
    duration = float(item.get("duration_sec") or 0.0)
    fps = float(item.get("fps") or 0.0)
    return int(round(duration * fps)) if duration and fps else 0


def keyframe_path(keyframes: list[dict[str, Any]], label: str, path_mode: str) -> str:
    for frame in keyframes:
        if frame.get("role") == label or frame.get("label") == label:
            return format_path(frame.get("image_path", ""), path_mode)
    return ""


def format_path(value: str, path_mode: str) -> str:
    path = ROOT / value
    if path_mode == "absolute":
        return str(path.resolve())
    return Path(value).as_posix()


def ffmpeg_arg(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def render_report(train: list[dict[str, Any]], val: list[dict[str, Any]], exports: list[Path]) -> str:
    lines = [
        "# Training Format Exports",
        "",
        "## Summary",
        f"- Train examples: {len(train)}",
        f"- Validation examples: {len(val)}",
        "",
        "## Files",
    ]
    lines.extend(f"- `{path.relative_to(ROOT).as_posix()}`" for path in exports)
    lines.extend(
        [
            "",
            "## Formats",
            "- VideoTuna CSV: `path, caption, fps, frames, height, width` plus keyframe metadata columns.",
            "- Open-Sora CSV: `path, text, fps, num_frames, height, width, aspect_ratio, resolution, ref`.",
            "- Native JSONL: preserves our full multi-keyframe schema for future custom training.",
            "",
            "## Important",
            "These exports do not copy external repo code. They only reshape our dataset metadata.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
