"""Create a tiny fake training log so the observer can be previewed locally."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write demo metrics/checkpoints/samples for the training observer.")
    parser.add_argument("--experiment-dir", default="experiments/lora_test")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--interval", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    experiment_dir = (ROOT / args.experiment_dir).resolve()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = experiment_dir / "training_metrics.jsonl"
    checkpoints_dir = experiment_dir / "checkpoints"
    samples_dir = experiment_dir / "validation_samples"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for step in range(0, args.steps + 1, args.interval):
        progress = step / max(1, args.steps)
        loss = 0.92 * math.exp(-1.7 * progress) + 0.18 + 0.015 * math.sin(step / 9)
        row = {
            "step": step,
            "epoch": round(progress * 17, 3),
            "loss": round(loss, 6),
            "lr": 0.000001,
            "gpu_vram_gb": 21.4,
            "seconds_per_step": round(2.6 - 0.4 * progress, 3),
        }
        if step in {25, 50, 75, 100}:
            row["val_loss"] = round(loss * 1.08 + 0.03, 6)
            row["checkpoint"] = f"checkpoints/step_{step:09d}/adapter_model.safetensors"
        rows.append(row)
        if step in {25, 50, 75, 100}:
            ckpt = checkpoints_dir / f"step_{step:09d}"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "adapter_model.safetensors.info.json").write_text(
                json.dumps(
                    {
                        "note": "Demo metadata only. Real GPU training will write LoRA tensor weights.",
                        "step": step,
                        "loss": row["loss"],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    copy_demo_samples(samples_dir)
    print(f"metrics: {metrics_path}")
    print(f"rows: {len(rows)}")
    print(f"samples_dir: {samples_dir}")
    return 0


def copy_demo_samples(samples_dir: Path) -> None:
    source = ROOT / "outputs/commons_009_Dominance_hierarchy_in_a_herd_of_horses/baseline_preview/final_baseline.mp4"
    if not source.exists():
        return
    for step in (25, 50, 75, 100):
        destination = samples_dir / f"sample_step_{step:09d}.mp4"
        if not destination.exists():
            shutil.copy2(source, destination)


if __name__ == "__main__":
    raise SystemExit(main())
