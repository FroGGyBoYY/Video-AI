# Video AI Architecture Lab

Budget-friendly research lab for text-to-video and future multi-keyframe
text-to-video generation.

The goal is not to clone a single model. The project studies common patterns
from open video generation systems and builds an original modular control layer
around them:

- timeline parsing,
- keyframe planning,
- dataset curation,
- LoRA training preparation,
- adapter-based model integration,
- local evaluation and human preference rating.

## Current Status

This repository currently contains:

- architecture notes and comparison reports,
- Python skeleton code for timeline/model/training/inference layers,
- dataset preparation scripts,
- local video rating UI,
- RunPod training notes,
- small generated `.mp4` samples from early Wan/VideoTuna LoRA experiments.

Heavy ML files are intentionally not committed. The real Wan/VideoTuna
checkpoints, downloaded datasets, and LoRA `.ckpt` files stay local or on a GPU
machine.

## What Works Now

Local, no-GPU:

- validate a timeline YAML,
- build a generation plan JSON,
- prepare small video/caption datasets,
- export VideoTuna CSV files,
- compare generated videos,
- collect human ratings.

GPU required:

- Wan/VideoTuna inference,
- LoRA training,
- longer generation batches,
- future keyframe/image-to-video experiments.

## Project Layout

```text
src/
  adapters/      model adapter interfaces
  core/          config, registry, logging helpers
  data/          dataset and metadata abstractions
  evaluation/    metrics and human rating helpers
  inference/     segment generation and stitching skeleton
  models/        abstract video model components
  timeline/      timeline schema, parser, validator, segmenter
  training/      trainer/checkpoint/loss skeleton

scripts/         local utilities and RunPod preparation scripts
configs/         model, training, and inference examples
docs/            architecture and workflow documentation
research/        architecture audits of reference projects
outputs/         small reports and generated demo videos
data/            small manifests/exports/feedback only
```

## Quick Local Demo

Validate the example multi-keyframe timeline and create a generation plan:

```bash
python scripts/plan_video.py configs/inference/multikeyframe_test.yaml
```

Open the generated comparison page:

```text
outputs/compare_baseline_vs_lora.html
```

Run the local rating UI:

```bash
python scripts/rate_videos.py
```

Then open:

```text
http://127.0.0.1:7860
```

## Generated Video Samples

The repository includes small early test videos under `outputs/`, including:

- base Wan/VideoTuna generation,
- LoRA 20-step test,
- LoRA 100-step test,
- horse-focused LoRA 300-step test,
- horse wide-dataset LoRA 600-step test,
- horse segment-dataset LoRA 1000-step test.

These are included for visual comparison and project history.

## GPU Workflow

The budget workflow is:

1. Prepare prompts, datasets, and configs locally.
2. Upload a small bundle to RunPod.
3. Run a short inference or LoRA training session.
4. Download `.mp4`, logs, and selected checkpoints.
5. Review locally and decide the next experiment before spending more GPU time.

Useful docs:

- `docs/no_gpu_work_plan.md`
- `docs/two_dollar_gpu_plan.md`
- `docs/cloud_training_runbook.md`
- `docs/human_feedback_loop.md`

## Reference Projects

The architecture research discusses:

- Wan / Wan2.x
- VideoTuna
- Open-Sora
- HunyuanVideo

Reference repositories are not included in this repo. See `research/` for
architecture notes and `NOTICE.md` for licensing guidance.

## License

The original code and documentation in this repository are released under the
MIT License. See `LICENSE`.

External models, datasets, and reference repositories have their own licenses
and terms.
