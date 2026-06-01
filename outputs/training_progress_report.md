# Training Progress Report

## Summary
- Status: observed
- Experiment dir: `experiments/lora_test`
- Metrics: `experiments/lora_test/training_metrics.jsonl`
- Metric rows: 21
- Latest step: 100
- First train loss: 1.1
- Latest train loss: 0.333169
- Best train loss: 0.333169
- Latest val loss: 0.389822
- Checkpoints found: 4
- Samples found: 4

## Loss Chart
![Training loss](outputs/training_loss_curve.svg)

## Latest Metrics
- step `65`: loss=0.496819, lr=1e-06, vram=21.4GB
- step `70`: loss=0.474840, lr=1e-06, vram=21.4GB
- step `75`: loss=0.450386, val_loss=0.516417, lr=1e-06, vram=21.4GB
- step `80`: loss=0.423787, lr=1e-06, vram=21.4GB
- step `85`: loss=0.396591, lr=1e-06, vram=21.4GB
- step `90`: loss=0.371052, lr=1e-06, vram=21.4GB
- step `95`: loss=0.349408, lr=1e-06, vram=21.4GB
- step `100`: loss=0.333169, val_loss=0.389822, lr=1e-06, vram=21.4GB

## Checkpoints
- `experiments/lora_test/checkpoints/step_000000025` (directory, 0.0 MB)
- `experiments/lora_test/checkpoints/step_000000050` (directory, 0.0 MB)
- `experiments/lora_test/checkpoints/step_000000075` (directory, 0.0 MB)
- `experiments/lora_test/checkpoints/step_000000100` (directory, 0.0 MB)

## Validation Samples
- `experiments/lora_test/validation_samples/sample_step_000000100.mp4` (0.225 MB)
- `experiments/lora_test/validation_samples/sample_step_000000025.mp4` (0.225 MB)
- `experiments/lora_test/validation_samples/sample_step_000000050.mp4` (0.225 MB)
- `experiments/lora_test/validation_samples/sample_step_000000075.mp4` (0.225 MB)

## How To Read This
- Loss should generally go down, but it does not guarantee beautiful video.
- Checkpoints are saved LoRA/model states.
- Validation samples are the real visual proof; compare them across steps.
