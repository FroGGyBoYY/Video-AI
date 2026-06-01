# GPU Provider Choice

Current goal: spend very little money to prove that our bundle can run on a
CUDA machine, load the dataset, and start a tiny LoRA smoke test.

Prices and availability change constantly. Always verify the final hourly price
inside the provider console before launching.

## Top 3 For This Project

### 1. RunPod

Best first choice for us.

Why:

- good balance of price and simplicity
- Pods are billed by the second
- no data ingress/egress fees for Pods according to RunPod docs
- easier UI than raw marketplace hosts
- enough for short smoke tests

Use first:

- RTX 4090 24GB if cheap and available
- A40/A6000 48GB if the price is still low enough
- A100 only if we deliberately want a faster short test

Avoid:

- long idle setup time
- huge persistent volumes
- leaving stopped/unused storage around without checking billing

### 2. Vast.ai

Best pure budget option, but rougher.

Why:

- usually among the cheapest GPU marketplaces
- large supply of RTX 4090/A40/A100-style machines
- good when we already know exactly what command to run

Tradeoffs:

- hosts vary in reliability
- marketplace pricing changes by host
- interruptible/bid instances can stop
- requires more careful filtering

Use after RunPod if:

- RunPod prices are too high
- we are comfortable checking host reliability, disk, CUDA image, and bandwidth

### 3. Lambda Cloud

Best clean/reliable option if available.

Why:

- simpler professional cloud experience
- official GPU cloud focused on ML
- transparent on-demand pricing page
- good support compared with peer-to-peer marketplaces

Tradeoffs:

- often more expensive than Vast
- availability can be limited
- may be less flexible for ultra-cheap consumer GPUs

Use if:

- we want less marketplace weirdness
- A10/A100 availability and hourly price fit the budget

## First Launch Target

For the first paid session:

```text
preferred: RunPod RTX 4090 24GB or A40/A6000 48GB
budget: $2
goal: smoke test, not full training
expected useful time: about 60-90 minutes depending on hourly price
```

## Stop Rules

Stop the machine immediately if:

- CUDA is not visible
- PyTorch cannot see the GPU
- dataset files are missing
- base checkpoints are missing
- setup takes more than half the budget window
- the first batch cannot load

## Next Command Sequence

On the GPU machine:

```bash
unzip cloud_training_bundle_with_data.zip -d video_ai_architecture_lab
cd video_ai_architecture_lab
python scripts/gpu_smoke_test.py --max-samples 8
python scripts/run_local_preflight.py --skip-bundle
cat experiments/gpu_training_commands.md
```

If all checks pass, run only the smallest VideoTuna/Wan LoRA batch test.

## Recommendation

Start with RunPod. Use Vast.ai only if RunPod is too expensive or unavailable.
Use Lambda if we want the least messy paid cloud experience and the price is
acceptable.
