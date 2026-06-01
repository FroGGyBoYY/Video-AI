# LoRA Training Dry Run

This report validates the experiment setup without running neural training.

## Status
- Status: ok
- Base model adapter: wan_adapter
- Output dir: experiments/lora_test

## Data
- Train examples: 22
- Validation examples: 5
- Train manifest: `data/manifests/train_curated.jsonl`
- Validation manifest: `data/manifests/val_curated.jsonl`

## Schedule
- Max optimizer steps: 100
- Batch size: 1
- Gradient accumulation: 4
- Effective batch size: 4
- Optimizer steps per epoch: 6
- Planned epochs over current data: 17

## Real Training Boundary
- install CUDA PyTorch on a GPU machine
- download/attach base model checkpoints
- encode videos to VAE latents
- train LoRA modules on denoiser attention layers
- validate with fixed timeline/keyframe prompts
