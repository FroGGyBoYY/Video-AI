# Training Observer

The model does not remember videos as files. Training changes numerical weights.
For our budget workflow, the first real model artifact should be a small LoRA
checkpoint, not a full base model.

## What We Watch

- `loss`: a number that estimates how wrong the model was on the current batch.
- `val_loss`: the same idea on held-out validation examples.
- checkpoints: saved model or LoRA weight files.
- validation samples: generated videos from fixed prompts/keyframes.

## Why One Video Is Seen Many Times

One pass over the training set is an `epoch`. With a tiny dataset, the same video
clips are shown many times across epochs. Each step can still differ because the
training code may choose different noise, frame windows, resizing, or order.

## How We Save Training

The base model is a large collection of tensor weights. A LoRA run saves a much
smaller set of extra tensors that can be attached to the base model later. These
files are usually `.safetensors`, `.pt`, `.pth`, or checkpoint folders.

## Commands

Create a local demo:

```powershell
python scripts\create_training_progress_demo.py
python scripts\observe_training_progress.py --experiment-dir experiments\lora_test
```

On a GPU machine after real training starts:

```bash
python scripts/observe_training_progress.py --experiment-dir experiments/lora_test
```

## Outputs

- `outputs/training_progress_report.md`
- `outputs/training_loss_curve.svg`
- `outputs/training_progress_summary.json`

Loss is useful, but sample videos matter more. A lower loss means the math is
going in the right direction; it does not automatically mean the generated video
looks good.
