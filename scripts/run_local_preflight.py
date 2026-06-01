"""Run the full local preflight before a GPU session.

This command keeps the project in a ready-to-upload state: it merges datasets,
rebuilds train/val manifests, curates captions, exports external repo formats,
runs dry checks, updates budget notes, and optionally rebuilds the cloud bundle.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    allow_failure: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 or self.allow_failure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local checks and packaging before GPU upload.")
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--gpu-smoke-samples", type=int, default=8)
    parser.add_argument("--budget-usd", type=float, default=2.0)
    parser.add_argument("--price-per-hour", type=float, default=1.29)
    parser.add_argument("--skip-bundle", action="store_true")
    parser.add_argument("--bundle-output", default="experiments/cloud_training_bundle_with_data.zip")
    parser.add_argument("--no-include-data", action="store_true", help="Create code-only bundle instead of data bundle.")
    parser.add_argument("--report", default="outputs/local_preflight_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results: list[CommandResult] = []

    commands = [
        [PYTHON, "scripts/check_training_environment.py"],
        [PYTHON, "scripts/merge_prepared_manifests.py"],
        [
            PYTHON,
            "scripts/validate_video_dataset.py",
            "--manifest",
            "data/manifests/video_tests_merged.jsonl",
            "--report",
            "outputs/merged_dataset_validation_report.md",
        ],
        [
            PYTHON,
            "scripts/build_training_manifest.py",
            "--input",
            "data/manifests/video_tests_merged.jsonl",
            "--val-every",
            str(args.val_every),
        ],
        [PYTHON, "scripts/curate_training_manifest.py"],
        [
            PYTHON,
            "scripts/export_training_formats.py",
            "--train",
            "data/manifests/train_curated.jsonl",
            "--val",
            "data/manifests/val_curated.jsonl",
        ],
        [PYTHON, "scripts/train_lora_dry_run.py", "--write-plan"],
        [PYTHON, "scripts/build_gpu_training_commands.py"],
        [
            PYTHON,
            "scripts/plan_budget_gpu_session.py",
            "--budget-usd",
            str(args.budget_usd),
            "--price-per-hour",
            str(args.price_per_hour),
        ],
        [PYTHON, "scripts/gpu_smoke_test.py", "--max-samples", str(args.gpu_smoke_samples)],
        [PYTHON, "scripts/observe_training_progress.py", "--experiment-dir", "experiments/lora_test"],
    ]

    for command in commands:
        results.append(run(command))
        if not results[-1].ok:
            write_report(args.report, results, args)
            return results[-1].returncode

    if not args.skip_bundle:
        bundle_command = [PYTHON, "scripts/create_cloud_training_bundle.py", "--output", args.bundle_output]
        if not args.no_include_data:
            bundle_command.insert(2, "--include-data")
        results.append(run(bundle_command))
        if not results[-1].ok:
            write_report(args.report, results, args)
            return results[-1].returncode

    write_report(args.report, results, args)
    print(f"preflight_report: {ROOT / args.report}")
    print("status: ok")
    return 0


def run(command: list[str], allow_failure: bool = False) -> CommandResult:
    print("\n$ " + " ".join(command))
    sys.stdout.flush()
    result = subprocess.run(command, cwd=ROOT)
    return CommandResult(command=command, returncode=result.returncode, allow_failure=allow_failure)


def write_report(path_value: str, results: list[CommandResult], args: argparse.Namespace) -> None:
    path = (ROOT / path_value).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    failed = [result for result in results if not result.ok]
    lines = [
        "# Local Preflight Report",
        "",
        "## Summary",
        f"- Status: {'ok' if not failed else 'failed'}",
        f"- Commands run: {len(results)}",
        f"- Failed commands: {len(failed)}",
        f"- GPU smoke samples: {args.gpu_smoke_samples}",
        f"- Budget: `${args.budget_usd:.2f}` at `${args.price_per_hour:.2f}/hour`",
        f"- Bundle output: `{args.bundle_output}`",
        "",
        "## Commands",
    ]
    for result in results:
        status = "OK" if result.ok else "FAILED"
        lines.append(f"- {status} `{format_command(result.command)}` -> {result.returncode}")
    lines.extend(
        [
            "",
            "## Next",
            "- Upload `experiments/cloud_training_bundle_with_data.zip` to a CUDA GPU machine.",
            "- Run the paid-session commands from `docs/two_dollar_gpu_plan.md`.",
            "- Stop the GPU machine if CUDA/checkpoints/batch loading fail.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_command(command: list[str]) -> str:
    return " ".join(command).replace(str(PYTHON), "python")


if __name__ == "__main__":
    raise SystemExit(main())
