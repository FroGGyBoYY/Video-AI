"""Plan a short, budget-limited GPU session."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


EXAMPLE_GPUS = [
    {"name": "RTX 6000 24GB", "price_per_hour": 0.69, "use": "cheapest useful smoke test"},
    {"name": "A6000 48GB", "price_per_hour": 1.09, "use": "better VRAM headroom"},
    {"name": "A10 24GB", "price_per_hour": 1.29, "use": "common 24GB baseline"},
    {"name": "A100 40GB", "price_per_hour": 1.99, "use": "fast short test"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a $-bounded GPU session plan.")
    parser.add_argument("--budget-usd", type=float, default=2.0)
    parser.add_argument("--price-per-hour", type=float, default=1.29)
    parser.add_argument("--setup-minutes", type=float, default=12.0)
    parser.add_argument("--shutdown-buffer-minutes", type=float, default=5.0)
    parser.add_argument("--output", default="outputs/budget_gpu_session_plan.md")
    parser.add_argument("--json-output", default="outputs/budget_gpu_session_plan.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bundle = ROOT / "experiments/cloud_training_bundle_with_data.zip"
    commands = ROOT / "experiments/gpu_training_commands.md"
    train_csv = ROOT / "data/exports/videotuna/train.csv"
    opensora_csv = ROOT / "data/exports/opensora/train.csv"
    train_manifest = ROOT / "data/manifests/train_curated.jsonl"
    val_manifest = ROOT / "data/manifests/val_curated.jsonl"

    total_minutes = args.budget_usd / args.price_per_hour * 60.0
    usable_minutes = max(0.0, total_minutes - args.setup_minutes - args.shutdown_buffer_minutes)
    plan = {
        "budget_usd": args.budget_usd,
        "price_per_hour": args.price_per_hour,
        "total_minutes": round(total_minutes, 1),
        "setup_minutes": args.setup_minutes,
        "shutdown_buffer_minutes": args.shutdown_buffer_minutes,
        "usable_minutes": round(usable_minutes, 1),
        "artifacts": {
            "bundle": artifact_info(bundle),
            "commands": artifact_info(commands),
            "videotuna_train_csv": artifact_info(train_csv),
            "opensora_train_csv": artifact_info(opensora_csv),
            "train_manifest": manifest_info(train_manifest),
            "val_manifest": manifest_info(val_manifest),
        },
        "example_gpu_minutes": [
            {
                **gpu,
                "minutes_for_budget": round(args.budget_usd / gpu["price_per_hour"] * 60.0, 1),
            }
            for gpu in EXAMPLE_GPUS
        ],
    }

    output_path = (ROOT / args.output).resolve()
    json_path = (ROOT / args.json_output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_report(plan), encoding="utf-8")
    json_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    print(f"budget_plan: {output_path}")
    print(f"budget_json: {json_path}")
    print(f"total_minutes: {plan['total_minutes']}")
    print(f"usable_minutes_after_setup: {plan['usable_minutes']}")
    return 0


def artifact_info(path: Path) -> dict[str, Any]:
    return {
        "path": rel(path),
        "exists": path.exists(),
        "size_mb": round(path.stat().st_size / 1024 / 1024, 2) if path.exists() else 0,
    }


def manifest_info(path: Path) -> dict[str, Any]:
    info = artifact_info(path)
    if path.exists():
        info["items"] = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    else:
        info["items"] = 0
    return info


def render_report(plan: dict[str, Any]) -> str:
    artifacts = plan["artifacts"]
    lines = [
        "# Budget GPU Session Plan",
        "",
        "This plan is designed for a short paid GPU session. Prices are examples;",
        "always verify the final hourly rate in the provider UI before launching.",
        "",
        "## Budget",
        f"- Budget: `${plan['budget_usd']:.2f}`",
        f"- Assumed price: `${plan['price_per_hour']:.2f}/hour`",
        f"- Total runtime at this price: `{plan['total_minutes']} minutes`",
        f"- Reserved setup time: `{plan['setup_minutes']} minutes`",
        f"- Shutdown/download buffer: `{plan['shutdown_buffer_minutes']} minutes`",
        f"- Usable experiment time: `{plan['usable_minutes']} minutes`",
        "",
        "## Example GPU Runtime For $2",
    ]
    for gpu in plan["example_gpu_minutes"]:
        lines.append(
            f"- {gpu['name']}: about `{gpu['minutes_for_budget']} min` at "
            f"`${gpu['price_per_hour']}/hour` - {gpu['use']}"
        )
    lines.extend(
        [
            "",
            "## Local Artifacts",
        ]
    )
    for name, info in artifacts.items():
        size = f", {info['size_mb']} MB" if "size_mb" in info else ""
        items = f", items={info['items']}" if "items" in info else ""
        lines.append(f"- {name}: exists={info['exists']}{size}{items} - `{info['path']}`")
    lines.extend(
        [
            "",
            "## $2 Session Order",
            "",
            "Do not start with full training. Start with a smoke test.",
            "",
            "```bash",
            "unzip cloud_training_bundle_with_data.zip -d video_ai_architecture_lab",
            "cd video_ai_architecture_lab",
            "python scripts/gpu_smoke_test.py --max-samples 4",
            "python scripts/merge_prepared_manifests.py",
            "python scripts/build_training_manifest.py --input data/manifests/video_tests_merged.jsonl --val-every 5",
            "python scripts/train_lora_dry_run.py --write-plan",
            "python scripts/curate_training_manifest.py",
            "python scripts/export_training_formats.py --train data/manifests/train_curated.jsonl --val data/manifests/val_curated.jsonl",
            "cat experiments/gpu_training_commands.md",
            "```",
            "",
            "If all checks pass and there is still time, run only the smallest batch-load",
            "test from the chosen external repo. Stop the machine before the budget is",
            "gone; download reports and checkpoints immediately.",
            "",
            "## Stop Rules",
            "- Stop if CUDA is not visible.",
            "- Stop if the first batch cannot load.",
            "- Stop if model checkpoints are missing.",
            "- Stop if setup takes more than half the paid window.",
            "- Stop before the shutdown buffer begins.",
        ]
    )
    return "\n".join(lines) + "\n"


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
