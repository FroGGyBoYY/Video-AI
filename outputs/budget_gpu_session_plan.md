# Budget GPU Session Plan

This plan is designed for a short paid GPU session. Prices are examples;
always verify the final hourly rate in the provider UI before launching.

## Budget
- Budget: `$2.00`
- Assumed price: `$1.29/hour`
- Total runtime at this price: `93.0 minutes`
- Reserved setup time: `12.0 minutes`
- Shutdown/download buffer: `5.0 minutes`
- Usable experiment time: `76.0 minutes`

## Example GPU Runtime For $2
- RTX 6000 24GB: about `173.9 min` at `$0.69/hour` - cheapest useful smoke test
- A6000 48GB: about `110.1 min` at `$1.09/hour` - better VRAM headroom
- A10 24GB: about `93.0 min` at `$1.29/hour` - common 24GB baseline
- A100 40GB: about `60.3 min` at `$1.99/hour` - fast short test

## Local Artifacts
- bundle: exists=True, 11.29 MB - `experiments/cloud_training_bundle_with_data.zip`
- commands: exists=True, 0.0 MB - `experiments/gpu_training_commands.md`
- videotuna_train_csv: exists=True, 0.02 MB - `data/exports/videotuna/train.csv`
- opensora_train_csv: exists=True, 0.02 MB - `data/exports/opensora/train.csv`
- train_manifest: exists=True, 0.05 MB, items=22 - `data/manifests/train_curated.jsonl`
- val_manifest: exists=True, 0.02 MB, items=5 - `data/manifests/val_curated.jsonl`

## $2 Session Order

Do not start with full training. Start with a smoke test.

```bash
unzip cloud_training_bundle_with_data.zip -d video_ai_architecture_lab
cd video_ai_architecture_lab
python scripts/gpu_smoke_test.py --max-samples 4
python scripts/merge_prepared_manifests.py
python scripts/build_training_manifest.py --input data/manifests/video_tests_merged.jsonl --val-every 5
python scripts/train_lora_dry_run.py --write-plan
python scripts/curate_training_manifest.py
python scripts/export_training_formats.py --train data/manifests/train_curated.jsonl --val data/manifests/val_curated.jsonl
cat experiments/gpu_training_commands.md
```

If all checks pass and there is still time, run only the smallest batch-load
test from the chosen external repo. Stop the machine before the budget is
gone; download reports and checkpoints immediately.

## Stop Rules
- Stop if CUDA is not visible.
- Stop if the first batch cannot load.
- Stop if model checkpoints are missing.
- Stop if setup takes more than half the paid window.
- Stop before the shutdown buffer begins.
