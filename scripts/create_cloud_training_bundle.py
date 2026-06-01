"""Create a compact zip bundle for moving the experiment to a GPU machine."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DEFAULT_DIRS = ["src", "scripts", "configs", "docs", "data/manifests", "data/exports"]
OPTIONAL_DATA_DIRS = ["data/clips", "data/keyframes"]
DEFAULT_FILES = [
    "experiments/gpu_training_commands.md",
    "experiments/lora_test/training_dry_run_report.md",
    "data/local_videos/README.md",
    "outputs/budget_gpu_session_plan.md",
    "outputs/budget_gpu_session_plan.json",
    "outputs/data_curation_report.md",
    "outputs/gpu_smoke_test_report.md",
    "outputs/local_preflight_report.md",
    "outputs/merged_dataset_report.md",
    "outputs/merged_dataset_validation_report.md",
    "outputs/training_format_exports.md",
    "outputs/training_environment_report.md",
    "outputs/training_loss_curve.svg",
    "outputs/training_progress_report.md",
    "outputs/training_progress_summary.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package project files for a cloud/GPU training run.")
    parser.add_argument("--output", default="experiments/cloud_training_bundle.zip")
    parser.add_argument("--include-data", action="store_true", help="Include prepared clips and keyframes.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dirs = list(DEFAULT_DIRS)
    if args.include_data:
        dirs.extend(OPTIONAL_DATA_DIRS)
    files = collect_files(dirs)
    files.extend(path for path in collect_explicit_files(DEFAULT_FILES) if path not in files)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in files:
            archive.write(file_path, file_path.relative_to(ROOT).as_posix())
    print(f"bundle: {output_path}")
    print(f"files: {len(files)}")
    print(f"size_mb: {output_path.stat().st_size / 1024 / 1024:.2f}")
    return 0


def collect_files(directories: list[str]) -> list[Path]:
    files: list[Path] = []
    for directory in directories:
        root = ROOT / directory
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)
    return sorted(files)


def collect_explicit_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for value in paths:
        path = ROOT / value
        if path.exists() and path.is_file():
            files.append(path)
    return files


if __name__ == "__main__":
    raise SystemExit(main())
