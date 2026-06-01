"""Validate prepared video/keyframe manifests and write a compact report."""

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
    parser = argparse.ArgumentParser(description="Validate local video dataset manifests.")
    parser.add_argument("--manifest", default="data/manifests/video_tests.jsonl")
    parser.add_argument("--report", default="outputs/dataset_validation_report.md")
    parser.add_argument("--min-keyframes", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = (ROOT / args.manifest).resolve()
    report_path = (ROOT / args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    items = load_jsonl(manifest_path)
    errors: list[str] = []
    warnings: list[str] = []
    licenses: dict[str, int] = {}
    total_duration = 0.0
    total_size = 0

    for item in items:
        item_id = str(item.get("id", "unknown"))
        clip_path = ROOT / str(item.get("clip_path", ""))
        if not clip_path.exists():
            errors.append(f"{item_id}: missing clip {clip_path}")
        else:
            total_size += clip_path.stat().st_size
        duration = float(item.get("duration_sec") or 0.0)
        total_duration += duration
        if duration <= 1.0:
            warnings.append(f"{item_id}: suspiciously short duration {duration:.3f}s")
        keyframes = item.get("keyframes") or []
        if len(keyframes) < args.min_keyframes:
            errors.append(f"{item_id}: only {len(keyframes)} keyframes")
        for frame in keyframes:
            image_path = ROOT / str(frame.get("image_path", ""))
            if not image_path.exists():
                errors.append(f"{item_id}: missing keyframe {image_path}")
        source = item.get("source") or {}
        license_name = str(source.get("license_short_name") or source.get("license") or "unknown")
        licenses[license_name] = licenses.get(license_name, 0) + 1
        if license_name == "unknown":
            warnings.append(f"{item_id}: unknown license")

    report_path.write_text(
        render_report(items, errors, warnings, licenses, total_duration, total_size),
        encoding="utf-8",
    )
    print(f"report: {report_path}")
    print(f"items: {len(items)} errors={len(errors)} warnings={len(warnings)}")
    return 1 if errors else 0


def render_report(
    items: list[dict[str, Any]],
    errors: list[str],
    warnings: list[str],
    licenses: dict[str, int],
    total_duration: float,
    total_size: int,
) -> str:
    lines = [
        "# Dataset Validation Report",
        "",
        "## Summary",
        f"- Prepared items: {len(items)}",
        f"- Total clip duration: {total_duration:.2f}s",
        f"- Total clip size: {total_size / 1024 / 1024:.2f} MB",
        f"- Errors: {len(errors)}",
        f"- Warnings: {len(warnings)}",
        "",
        "## Licenses",
    ]
    for license_name, count in sorted(licenses.items()):
        lines.append(f"- {license_name}: {count}")
    if errors:
        lines.extend(["", "## Errors"])
        lines.extend(f"- {error}" for error in errors)
    if warnings:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.extend(["", "## Items"])
    for item in items:
        keyframes = item.get("keyframes") or []
        source = item.get("source") or {}
        lines.extend(
            [
                f"- {item.get('id')}",
                f"  - Clip: {item.get('clip_path')}",
                f"  - Duration: {item.get('duration_sec')}s",
                f"  - Keyframes: {len(keyframes)}",
                f"  - License: {source.get('license_short_name') or source.get('license') or 'unknown'}",
            ]
        )
    return "\n".join(lines) + "\n"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


if __name__ == "__main__":
    raise SystemExit(main())
