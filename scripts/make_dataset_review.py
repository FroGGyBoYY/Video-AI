"""Create a markdown contact sheet for quick human dataset review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a markdown review sheet with keyframe thumbnails.")
    parser.add_argument("--manifest", default="data/manifests/video_tests.jsonl")
    parser.add_argument("--output", default="outputs/dataset_review.md")
    parser.add_argument("--limit", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = (ROOT / args.manifest).resolve()
    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(manifest_path)[: args.limit]
    output_path.write_text(render_review(items), encoding="utf-8")
    print(f"review: {output_path}")
    print(f"items: {len(items)}")
    return 0


def render_review(items: list[dict[str, Any]]) -> str:
    lines = [
        "# Dataset Review",
        "",
        "This file is for fast visual checking. The scripts validate paths, sizes,",
        "licenses, and keyframes automatically, but a human should occasionally",
        "scan whether captions match the visible content.",
        "",
    ]
    for item in items:
        source = item.get("source") or {}
        caption = str(source.get("caption") or "")[:500]
        lines.extend(
            [
                f"## {item.get('id')}",
                "",
                f"- Clip: `{item.get('clip_path')}`",
                f"- Timeline: `{item.get('timeline_path')}`",
                f"- Duration: `{item.get('duration_sec')}s`",
                f"- License: `{source.get('license_short_name') or source.get('license') or 'unknown'}`",
                f"- Page: {source.get('page_url', '')}",
                "",
                caption,
                "",
                "| start | middle | end |",
                "| --- | --- | --- |",
            ]
        )
        frames = item.get("keyframes") or []
        cells = []
        for frame in frames[:3]:
            image_path = ROOT / str(frame.get("image_path", ""))
            label = str(frame.get("label") or "keyframe")
            cells.append(f"![{label}]({image_path.as_posix()})")
        while len(cells) < 3:
            cells.append("")
        lines.extend(["| " + " | ".join(cells) + " |", ""])
    return "\n".join(lines) + "\n"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


if __name__ == "__main__":
    raise SystemExit(main())
