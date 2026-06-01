# Two Dollar GPU Plan

The first paid session is not for heroic full training. It is for proving that a
GPU machine can load our package, see CUDA, read our exported CSV files, and
start the chosen training stack.

## Local Before Paying

```powershell
python scripts\run_local_preflight.py
```

## Paid Session Goal

Use the first session for smoke tests only:

```bash
unzip cloud_training_bundle_with_data.zip -d video_ai_architecture_lab
cd video_ai_architecture_lab
python scripts/gpu_smoke_test.py --max-samples 4
python scripts/merge_prepared_manifests.py
python scripts/build_training_manifest.py --input data/manifests/video_tests_merged.jsonl --val-every 5
python scripts/train_lora_dry_run.py --write-plan
python scripts/curate_training_manifest.py
python scripts/export_training_formats.py --train data/manifests/train_curated.jsonl --val data/manifests/val_curated.jsonl
python scripts/observe_training_progress.py --experiment-dir experiments/lora_test
cat experiments/gpu_training_commands.md
```

If CUDA is visible and CSV loading is clean, then run the smallest possible
external-repo batch test.

## What Not To Do

- Do not download huge datasets during the paid session.
- Do not start a multi-hour training run.
- Do not keep the machine running while reading docs.
- Do not store data long-term on the GPU provider unless you understand storage
  billing.

## Best First GPU Type

For our first paid test, prefer a cheap 24 GB or 48 GB NVIDIA GPU. The exact
price changes by provider and availability, so check it at launch time. A 48 GB
card is more comfortable, but a cheap 24 GB card is enough for smoke tests.

## Provider Order

See `docs/gpu_provider_choice.md`.

1. RunPod: best first balance of simplicity and cost.
2. Vast.ai: cheapest marketplace path, but more manual/risky.
3. Lambda Cloud: cleaner professional cloud, often less cheap.

## Success Criteria

- `gpu_smoke_test.py` returns zero errors.
- CUDA device name and VRAM appear in the report.
- `train_lora_dry_run.py` returns `status: ok`.
- `data/exports/videotuna/train.csv` and `data/exports/opensora/train.csv`
  load with no missing files.
- `outputs/training_progress_report.md` and `outputs/training_loss_curve.svg`
  can be generated after real or demo metrics exist.
- We stop the machine with reports downloaded.
