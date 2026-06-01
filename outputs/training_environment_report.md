# Training Environment Report

## Machine
- Platform: Windows-11-10.0.26200-SP0
- Python: 3.13.5
- CPU cores: 8
- Disk free: 275.8 GB
- ffmpeg: yes
- ffprobe: yes

## GPU
- No NVIDIA GPU detected: nvidia-smi not found

## Torch
- Installed: False
- CUDA available: False

## Manifests
- train: exists=True items=22 missing_files=0
- val: exists=True items=5 missing_files=0

## Decision
- Local machine is good for data preparation and dry-runs.
- Real video LoRA training should run on a CUDA GPU machine.
- Target a GPU with at least 24 GB VRAM for first experiments.
