"""Dry-run a LoRA video training experiment without importing heavy ML stacks."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.timeline.parser import parse_yaml_like


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and plan a LoRA training run without training.")
    parser.add_argument("config", nargs="?", default="configs/training/lora_test.yaml")
    parser.add_argument("--write-plan", action="store_true", help="Write training_dry_run.json/report.md.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = (ROOT / args.config).resolve()
    config = parse_yaml_like(config_path.read_text(encoding="utf-8"))
    training = ensure_mapping(config.get("training"), "training")
    lora = ensure_mapping(config.get("lora"), "lora")

    train_manifest = (ROOT / str(training.get("train_manifest"))).resolve()
    val_manifest = (ROOT / str(training.get("val_manifest"))).resolve()
    train = load_jsonl(train_manifest)
    val = load_jsonl(val_manifest)
    errors = validate_examples(train, "train") + validate_examples(val, "val")

    batch_size = positive_int(training.get("batch_size"), "batch_size")
    accumulation = positive_int(training.get("gradient_accumulation_steps"), "gradient_accumulation_steps")
    max_steps = positive_int(training.get("max_steps"), "max_steps")
    micro_batches_per_epoch = max(1, math.ceil(len(train) / batch_size))
    optimizer_steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / accumulation))
    planned_epochs = math.ceil(max_steps / optimizer_steps_per_epoch)
    effective_batch = batch_size * accumulation

    plan = {
        "status": "ok" if not errors else "errors",
        "config_path": str(config_path.relative_to(ROOT).as_posix()),
        "experiment": {
            "mode": training.get("mode"),
            "base_model": training.get("base_model"),
            "output_dir": training.get("output_dir"),
            "precision": training.get("precision"),
            "learning_rate": training.get("learning_rate"),
            "max_steps": max_steps,
            "batch_size": batch_size,
            "gradient_accumulation_steps": accumulation,
            "effective_batch_size": effective_batch,
            "micro_batches_per_epoch": micro_batches_per_epoch,
            "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
            "planned_epochs": planned_epochs,
        },
        "lora": {
            "rank": lora.get("rank"),
            "alpha": lora.get("alpha"),
            "dropout": lora.get("dropout"),
            "target_modules": lora.get("target_modules"),
        },
        "data": {
            "train_examples": len(train),
            "val_examples": len(val),
            "train_manifest": str(train_manifest.relative_to(ROOT).as_posix()),
            "val_manifest": str(val_manifest.relative_to(ROOT).as_posix()),
        },
        "errors": errors,
        "next_real_training_boundary": [
            "install CUDA PyTorch on a GPU machine",
            "download/attach base model checkpoints",
            "encode videos to VAE latents",
            "train LoRA modules on denoiser attention layers",
            "validate with fixed timeline/keyframe prompts",
        ],
    }

    print_summary(plan)
    if args.write_plan:
        output_dir = (ROOT / str(training.get("output_dir", "experiments/lora_test"))).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "training_dry_run.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        (output_dir / "training_dry_run_report.md").write_text(render_report(plan), encoding="utf-8")
        print(f"dry_run_plan: {output_dir / 'training_dry_run.json'}")
        print(f"dry_run_report: {output_dir / 'training_dry_run_report.md'}")
    return 1 if errors else 0


def ensure_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return value


def positive_int(value: Any, name: str) -> int:
    number = int(value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_examples(items: list[dict[str, Any]], split: str) -> list[str]:
    errors: list[str] = []
    for item in items:
        item_id = item.get("id", "unknown")
        clip = ROOT / str(item.get("clip_path", ""))
        if not clip.exists():
            errors.append(f"{split}/{item_id}: missing clip {clip}")
        if not item.get("caption"):
            errors.append(f"{split}/{item_id}: empty caption")
        keyframes = item.get("keyframes") or []
        if len(keyframes) < 2:
            errors.append(f"{split}/{item_id}: expected at least 2 keyframes")
        for frame in keyframes:
            image = ROOT / str(frame.get("image_path", ""))
            if not image.exists():
                errors.append(f"{split}/{item_id}: missing keyframe {image}")
    return errors


def print_summary(plan: dict[str, Any]) -> None:
    experiment = plan["experiment"]
    data = plan["data"]
    print(f"status: {plan['status']}")
    print(f"train_examples: {data['train_examples']}")
    print(f"val_examples: {data['val_examples']}")
    print(f"effective_batch_size: {experiment['effective_batch_size']}")
    print(f"optimizer_steps_per_epoch: {experiment['optimizer_steps_per_epoch']}")
    print(f"planned_epochs: {experiment['planned_epochs']}")
    if plan["errors"]:
        print("errors:")
        for error in plan["errors"]:
            print(f"- {error}")


def render_report(plan: dict[str, Any]) -> str:
    experiment = plan["experiment"]
    data = plan["data"]
    lines = [
        "# LoRA Training Dry Run",
        "",
        "This report validates the experiment setup without running neural training.",
        "",
        "## Status",
        f"- Status: {plan['status']}",
        f"- Base model adapter: {experiment['base_model']}",
        f"- Output dir: {experiment['output_dir']}",
        "",
        "## Data",
        f"- Train examples: {data['train_examples']}",
        f"- Validation examples: {data['val_examples']}",
        f"- Train manifest: `{data['train_manifest']}`",
        f"- Validation manifest: `{data['val_manifest']}`",
        "",
        "## Schedule",
        f"- Max optimizer steps: {experiment['max_steps']}",
        f"- Batch size: {experiment['batch_size']}",
        f"- Gradient accumulation: {experiment['gradient_accumulation_steps']}",
        f"- Effective batch size: {experiment['effective_batch_size']}",
        f"- Optimizer steps per epoch: {experiment['optimizer_steps_per_epoch']}",
        f"- Planned epochs over current data: {experiment['planned_epochs']}",
        "",
        "## Real Training Boundary",
    ]
    lines.extend(f"- {item}" for item in plan["next_real_training_boundary"])
    if plan["errors"]:
        lines.extend(["", "## Errors"])
        lines.extend(f"- {error}" for error in plan["errors"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
