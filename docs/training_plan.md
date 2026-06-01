# Training Plan

Training is intentionally not part of the first MVP. The first goal is a reliable director/planning layer.

## Phase 0: Planning MVP

Implemented:

- `timeline.yaml` input
- validation warnings/errors
- segment planning
- `generation_plan.json`
- `report.md`
- Wan dry-run commands

## Phase 1: Adapter Execution

Add:

- Wan checkpoint path validation
- dry-run to real execution switch
- per-segment output registry
- failure recovery per segment
- ffmpeg stitching

## Phase 2: Dataset Pipeline

Add:

- CSV/JSONL manifest
- video metadata probing
- frame sampling
- captions and timeline labels
- keyframe extraction
- train/validation splits

Recommended fields:

```text
path, caption, fps, frames, width, height, keyframe_paths, motion_tags, camera_tags
```

## Phase 3: LoRA Fine-Tuning

Start with adapter-compatible LoRA training:

- Freeze VAE and text encoders
- Train denoiser LoRA modules only
- Save selected trainable modules
- Validate with a fixed prompt/keyframe suite

Conceptual references:

- VideoTuna `GenerationBase.instantiate_lora`
- Open-Sora diffusion LoRA training via PEFT and ColossalAI booster

Local preparation now includes:

- `configs/training/lora_test.yaml`
- `scripts/check_training_environment.py`
- `scripts/train_lora_dry_run.py`
- `scripts/create_cloud_training_bundle.py`
- `docs/cloud_training_runbook.md`

These do not train locally. They validate manifests, estimate the training
schedule, and package a GPU-ready experiment bundle.

## Phase 4: Native Model Research

Only after the director layer and adapter execution work:

- Implement small internal text encoder adapter
- Implement latent shape utilities
- Choose VAE dependency or train a small VAE
- Prototype a tiny DiT/flow scheduler on synthetic data
- Add keyframe conditioning modules

## Phase 5: Evaluation

Add automated and human review:

- Prompt adherence
- Keyframe adherence
- Subject consistency
- Motion smoothness
- Flicker/temporal stability
- Human preference ratings
