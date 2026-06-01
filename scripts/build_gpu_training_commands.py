"""Write dry-run GPU training commands for supported external repos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate GPU-side training command notes.")
    parser.add_argument("--output", default="experiments/gpu_training_commands.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_commands(), encoding="utf-8")
    print(f"commands: {output_path}")
    return 0


def render_commands() -> str:
    return """# GPU Training Commands

These commands are intended for a CUDA GPU machine after unpacking
`cloud_training_bundle_with_data.zip` at the project root.

## Preflight

```bash
python scripts/check_training_environment.py
python scripts/validate_video_dataset.py --manifest data/manifests/video_tests.jsonl
python scripts/merge_prepared_manifests.py
python scripts/build_training_manifest.py --input data/manifests/video_tests_merged.jsonl --val-every 5
python scripts/curate_training_manifest.py
python scripts/train_lora_dry_run.py --write-plan
python scripts/export_training_formats.py --train data/manifests/train_curated.jsonl --val data/manifests/val_curated.jsonl
python scripts/observe_training_progress.py --experiment-dir experiments/lora_test
```

## VideoTuna / Wan LoRA Dry Command

VideoTuna has a Wan LoRA config that reads CSV through
`videotuna.data.datasets.DatasetFromCSV`. Our exported CSV is:

```text
data/exports/videotuna/train.csv
data/exports/videotuna/val.csv
```

Example command:

```bash
cd external_repos/VideoTuna
python scripts/train_new.py \\
  -b configs/008_wanvideo/wan2_1_t2v_14B_lora.yaml \\
  --train.data.params.train.params.csv_path ../../data/exports/videotuna/train.csv \\
  --train.data.params.train.params.height 480 \\
  --train.data.params.train.params.width 832 \\
  --train.data.params.train.params.num_frames 37 \\
  --train.data.params.train.params.frame_interval 1 \\
  --train.data.params.batch_size 1 \\
  --train.lightning.trainer.accumulate_grad_batches 4 \\
  --train.lightning.callbacks.model_checkpoint.params.every_n_train_steps 25 \\
  --train.logdir ../../experiments/videotuna_wan_lora \\
  --train.name local_multikeyframe_wan_lora
```

This is the closest first real path for Wan-style LoRA because VideoTuna already
contains Wan LoRA config wiring.

## Open-Sora CSV Dry Command

Open-Sora uses a `video_text` dataset that reads CSV/Parquet through `data_path`.
Our exported CSV is:

```text
data/exports/opensora/train.csv
data/exports/opensora/val.csv
```

Example command:

```bash
cd external_repos/Open-Sora
torchrun --nproc_per_node 1 scripts/diffusion/train.py \\
  configs/diffusion/train/stage1_i2v.py \\
  --dataset.data_path ../../data/exports/opensora/train.csv \\
  --batch_size 1 \\
  --accumulation_steps 4 \\
  --epochs 25 \\
  --outputs ../../experiments/opensora_lora \\
  --exp_name local_multikeyframe_opensora_lora \\
  --lora_config "{'r': 16, 'lora_alpha': 16, 'target_modules': ['q', 'k', 'v', 'o'], 'lora_dropout': 0.0}"
```

This path is more experimental for our keyframe goal. Open-Sora can represent
reference images via the `ref` column, but training behavior still depends on
the selected condition config.

## What To Check On GPU

- CUDA is visible in `check_training_environment.py`.
- Base checkpoints are present.
- First batch loads from the exported CSV.
- Video latents encode without NaN.
- LoRA checkpoint is saved under the experiment output folder.
- `observe_training_progress.py` writes a loss chart and progress report.
"""


if __name__ == "__main__":
    raise SystemExit(main())
