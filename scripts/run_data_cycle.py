"""Run one conservative dataset growth cycle end to end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download, prepare, plan, validate, and report dataset samples.")
    parser.add_argument("--skip-download", action="store_true", help="Use already downloaded raw videos.")
    parser.add_argument("--max-videos", type=int, default=10, help="New videos to request from Commons.")
    parser.add_argument("--max-items", type=int, default=100, help="Raw manifest items to prepare.")
    parser.add_argument("--max-total-mb", type=float, default=500.0)
    parser.add_argument("--max-video-mb", type=float, default=70.0)
    parser.add_argument("--pause-sec", type=float, default=20.0)
    parser.add_argument("--clip-duration", type=float, default=6.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=854)
    parser.add_argument("--force-prepare", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.skip_download:
        download_code = run(
            [
                PYTHON,
                "scripts/download_commons_sample.py",
                "--max-videos",
                str(args.max_videos),
                "--max-total-mb",
                str(args.max_total_mb),
                "--max-video-mb",
                str(args.max_video_mb),
                "--min-duration-sec",
                "2",
                "--min-free-gb",
                "100",
                "--search-limit",
                "80",
                "--pause-sec",
                str(args.pause_sec),
            ],
            allow_failure=True,
        )
        if download_code != 0:
            print("Download did not finish cleanly; continuing with successfully downloaded files.")

    prepare_command = [
        PYTHON,
        "scripts/prepare_video_tests.py",
        "--max-items",
        str(args.max_items),
        "--clip-duration",
        str(args.clip_duration),
        "--fps",
        str(args.fps),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
    ]
    if args.force_prepare:
        prepare_command.append("--force")
    run(prepare_command)

    timeline_dir = ROOT / "configs/inference/generated_tests"
    for timeline_path in sorted(timeline_dir.glob("*.yaml")):
        run([PYTHON, "scripts/plan_video.py", str(timeline_path)])

    run([PYTHON, "scripts/build_training_manifest.py", "--input", "data/manifests/video_tests.jsonl", "--val-every", "5"])
    run([PYTHON, "scripts/curate_training_manifest.py"])
    run([PYTHON, "scripts/validate_video_dataset.py", "--manifest", "data/manifests/video_tests.jsonl"])
    run([PYTHON, "scripts/make_dataset_review.py", "--manifest", "data/manifests/video_tests.jsonl", "--limit", "50"])
    return 0


def run(command: list[str], allow_failure: bool = False) -> int:
    print("\n$ " + " ".join(command))
    sys.stdout.flush()
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0 and not allow_failure:
        raise SystemExit(result.returncode)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
