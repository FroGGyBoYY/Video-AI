# Cloud Training Runbook

This project is ready for local data preparation, dry-runs, and baseline video
previews. Real video LoRA training should run on a CUDA GPU machine.

## Local Responsibilities

- Grow the dataset slowly with `scripts/run_data_cycle.py`.
- Keep `data/manifests/train_multikeyframe.jsonl` and
  `data/manifests/val_multikeyframe.jsonl` valid.
- Keep `data/manifests/train_curated.jsonl` and
  `data/manifests/val_curated.jsonl` ready for actual LoRA smoke runs.
- Review `outputs/dataset_review.md` occasionally by eye.
- Run `scripts/train_lora_dry_run.py --write-plan` before any GPU session.

## GPU Machine Responsibilities

- Install CUDA-compatible PyTorch.
- Attach/download the base model checkpoints.
- Run VAE/text encoding caches.
- Train LoRA modules on denoiser attention layers.
- Save checkpoints and validation videos.
- Download only the LoRA/checkpoint artifacts and reports back to the local
  machine.

## Minimum First Experiment

Local preflight before uploading:

```powershell
python scripts\run_local_preflight.py
```

GPU machine preflight after unpacking:

```powershell
python scripts\check_training_environment.py
python scripts\validate_video_dataset.py
python scripts\gpu_smoke_test.py --max-samples 4
python scripts\merge_prepared_manifests.py
python scripts\build_training_manifest.py --input data\manifests\video_tests_merged.jsonl --val-every 5
python scripts\curate_training_manifest.py
python scripts\train_lora_dry_run.py --write-plan
python scripts\export_training_formats.py --train data\manifests\train_curated.jsonl --val data\manifests\val_curated.jsonl
python scripts\build_gpu_training_commands.py
python scripts\observe_training_progress.py --experiment-dir experiments\lora_test
```

For a tiny paid test, see `docs/two_dollar_gpu_plan.md`.

For the first real LoRA experiment, target a GPU with at least 24 GB VRAM. Use
small settings first:

- resolution: `854x480`
- fps: `12`
- clip duration: `6s`
- batch size: `1`
- gradient accumulation: `4`
- LoRA rank: `16`
- max steps: `100-500`

## Bundle For Upload

```powershell
python scripts\create_cloud_training_bundle.py --include-data
```

The bundle includes project code, configs, docs, manifests, prepared clips, and
keyframes. It intentionally does not include the reference repositories or large
model checkpoints.

## External Training Formats

Generate repo-compatible exports:

```powershell
python scripts\curate_training_manifest.py
python scripts\export_training_formats.py --train data\manifests\train_curated.jsonl --val data\manifests\val_curated.jsonl
```

This writes:

- `data/exports/videotuna/train.csv`
- `data/exports/videotuna/val.csv`
- `data/exports/opensora/train.csv`
- `data/exports/opensora/val.csv`
- `data/exports/multikeyframe/train.jsonl`
- `data/exports/multikeyframe/val.jsonl`

Then generate command notes:

```powershell
python scripts\build_gpu_training_commands.py
```

## What Counts As Success

- The training process loads the train/val manifests.
- The first batch can be encoded into video latents.
- Loss decreases without NaN.
- Validation generates fixed prompt/keyframe samples.
- `outputs/training_progress_report.md` summarizes loss, checkpoints, and samples.
- The produced LoRA checkpoint can be used by an adapter without modifying the
  core timeline pipeline.
