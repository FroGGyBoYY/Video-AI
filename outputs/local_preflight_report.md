# Local Preflight Report

## Summary
- Status: ok
- Commands run: 12
- Failed commands: 0
- GPU smoke samples: 8
- Budget: `$2.00` at `$1.29/hour`
- Bundle output: `experiments/cloud_training_bundle_with_data.zip`

## Commands
- OK `python scripts/check_training_environment.py` -> 0
- OK `python scripts/merge_prepared_manifests.py` -> 0
- OK `python scripts/validate_video_dataset.py --manifest data/manifests/video_tests_merged.jsonl --report outputs/merged_dataset_validation_report.md` -> 0
- OK `python scripts/build_training_manifest.py --input data/manifests/video_tests_merged.jsonl --val-every 5` -> 0
- OK `python scripts/curate_training_manifest.py` -> 0
- OK `python scripts/export_training_formats.py --train data/manifests/train_curated.jsonl --val data/manifests/val_curated.jsonl` -> 0
- OK `python scripts/train_lora_dry_run.py --write-plan` -> 0
- OK `python scripts/build_gpu_training_commands.py` -> 0
- OK `python scripts/plan_budget_gpu_session.py --budget-usd 2.0 --price-per-hour 1.29` -> 0
- OK `python scripts/gpu_smoke_test.py --max-samples 8` -> 0
- OK `python scripts/observe_training_progress.py --experiment-dir experiments/lora_test` -> 0
- OK `python scripts/create_cloud_training_bundle.py --include-data --output experiments/cloud_training_bundle_with_data.zip` -> 0

## Next
- Upload `experiments/cloud_training_bundle_with_data.zip` to a CUDA GPU machine.
- Run the paid-session commands from `docs/two_dollar_gpu_plan.md`.
- Stop the GPU machine if CUDA/checkpoints/batch loading fail.
