"""Merge prepared video manifests from multiple sources."""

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
    parser = argparse.ArgumentParser(description="Merge prepared JSONL manifests into one dataset.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "data/manifests/video_tests.jsonl",
            "data/manifests/pexels_video_tests.jsonl",
            "data/manifests/pixabay_video_tests.jsonl",
            "data/manifests/local_video_tests.jsonl",
        ],
    )
    parser.add_argument("--output", default="data/manifests/video_tests_merged.jsonl")
    parser.add_argument("--report", default="outputs/merged_dataset_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = (ROOT / args.output).resolve()
    report_path = (ROOT / args.report).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    merged: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    source_counts: dict[str, int] = {}
    skipped_missing: list[str] = []
    skipped_duplicate = 0

    for value in args.inputs:
        path = ROOT / value
        if not path.exists():
            skipped_missing.append(value)
            continue
        items = load_jsonl(path)
        added = 0
        for item in items:
            key = str(item.get("clip_path") or item.get("id") or "")
            if not key or key in seen_keys:
                skipped_duplicate += 1
                continue
            seen_keys.add(key)
            merged.append(item)
            added += 1
        source_counts[value] = added

    write_jsonl(output_path, merged)
    report_path.write_text(render_report(merged, source_counts, skipped_missing, skipped_duplicate, output_path), encoding="utf-8")
    print(f"merged_manifest: {output_path}")
    print(f"report: {report_path}")
    print(f"items: {len(merged)}")
    return 0 if merged else 1


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")


def render_report(
    items: list[dict[str, Any]],
    source_counts: dict[str, int],
    skipped_missing: list[str],
    skipped_duplicate: int,
    output_path: Path,
) -> str:
    licenses = sorted(
        {
            str((item.get("source") or {}).get("license") or (item.get("source") or {}).get("license_short_name") or "")
            for item in items
        }
    )
    licenses = [license_name for license_name in licenses if license_name]
    total_duration = sum(float(item.get("duration_sec") or 0.0) for item in items)
    lines = [
        "# Merged Dataset Report",
        "",
        "## Summary",
        f"- Output: `{output_path.relative_to(ROOT).as_posix()}`",
        f"- Items: {len(items)}",
        f"- Total prepared duration: {total_duration:.2f}s",
        f"- Duplicates skipped: {skipped_duplicate}",
        "",
        "## Sources",
    ]
    if source_counts:
        lines.extend(f"- `{path}`: {count}" for path, count in source_counts.items())
    else:
        lines.append("- none")
    if skipped_missing:
        lines.extend(["", "## Missing Optional Inputs"])
        lines.extend(f"- `{path}`" for path in skipped_missing)
    lines.extend(["", "## Licenses"])
    lines.extend(f"- {license_name}" for license_name in licenses) if licenses else lines.append("- none")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
