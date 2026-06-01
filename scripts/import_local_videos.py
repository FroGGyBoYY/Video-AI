"""Import user-provided local videos into a raw manifest.

This is the no-API path: drop legal videos into `data/local_videos`, then run
this script to create metadata compatible with `prepare_video_tests.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
VIDEO_SUFFIXES = {".mp4", ".webm", ".mov", ".mkv", ".ogv", ".ogg"}
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import local video files into a raw JSONL manifest.")
    parser.add_argument("--input-dir", default="data/local_videos")
    parser.add_argument("--manifest", default="data/manifests/local_raw.jsonl")
    parser.add_argument("--caption-mode", choices=["filename", "sidecar"], default="filename")
    parser.add_argument("--license", default="local permission required")
    parser.add_argument("--license-url", default="")
    parser.add_argument("--artist", default="")
    parser.add_argument("--copy-to", default=None, help="Optional directory to copy imported files into.")
    parser.add_argument("--min-duration-sec", type=float, default=2.0)
    parser.add_argument("--max-video-mb", type=float, default=500.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_tool("ffprobe")
    input_dir = (ROOT / args.input_dir).resolve()
    manifest_path = (ROOT / args.manifest).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if not input_dir.exists():
        input_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created empty input folder: {input_dir}")
        print("Add legal videos there, then run this command again.")
        return 1

    existing = load_manifest(manifest_path)
    existing_paths = {item.get("local_path") for item in existing}
    videos = sorted(path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES)
    imported: list[dict[str, Any]] = []
    for video_path in videos:
        target_path = maybe_copy(video_path, args.copy_to)
        rel_path = rel(target_path)
        if rel_path in existing_paths:
            continue
        size_mb = target_path.stat().st_size / 1024 / 1024
        if size_mb > args.max_video_mb:
            print(f"Skipping too-large file: {target_path.name} ({size_mb:.1f} MB)")
            continue
        meta = probe_video(target_path)
        duration = float(meta.get("duration_sec") or 0.0)
        if duration < args.min_duration_sec:
            print(f"Skipping too-short file: {target_path.name} ({duration:.2f}s)")
            continue
        caption = caption_for(video_path, args.caption_mode)
        item = {
            "id": slugify(video_path.stem),
            "title": caption,
            "caption": caption,
            "source_url": "",
            "page_url": "",
            "mime": "video/" + target_path.suffix.lower().lstrip("."),
            "media_type": "VIDEO",
            "size_bytes": target_path.stat().st_size,
            "size_mb": round(size_mb, 2),
            "width": meta.get("width"),
            "height": meta.get("height"),
            "duration_sec": duration,
            "license": args.license,
            "license_short_name": args.license,
            "license_url": args.license_url,
            "usage_terms": "",
            "artist": args.artist,
            "attribution": args.artist,
            "credit": args.artist,
            "downloaded_from": "local import",
            "query": "",
            "local_path": rel_path,
        }
        imported.append(item)
        existing_paths.add(rel_path)

    if imported:
        with manifest_path.open("a", encoding="utf-8") as handle:
            for item in imported:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Manifest: {manifest_path}")
    print(f"Imported: {len(imported)}")
    print(f"Scanned videos: {len(videos)}")
    return 0 if imported or videos else 1


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"{name} is required but was not found in PATH")


def maybe_copy(path: Path, copy_to: str | None) -> Path:
    if not copy_to:
        return path
    output_dir = (ROOT / copy_to).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / path.name
    if path.resolve() != target.resolve() and not target.exists():
        shutil.copy2(path, target)
    return target


def caption_for(path: Path, mode: str) -> str:
    if mode == "sidecar":
        sidecar = path.with_suffix(".txt")
        if sidecar.exists():
            text = sidecar.read_text(encoding="utf-8").strip()
            if text:
                return normalize_caption(text)
    return normalize_caption(path.stem)


def normalize_caption(value: str) -> str:
    value = re.sub(r"[_-]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" ,.;:-")


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        ffmpeg_arg(path),
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return {}
    data = json.loads(result.stdout)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    return {
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration_sec": float(fmt.get("duration") or 0.0),
    }


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value[:100] or "local_video"


def ffmpeg_arg(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
