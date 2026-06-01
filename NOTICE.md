# Notice

This repository contains an original modular skeleton for a budget
text-to-video and multi-keyframe video generation lab.

The project was architected after studying public open-source video generation
repositories such as Wan, VideoTuna, Open-Sora, and HunyuanVideo. Their source
code and model checkpoints are not vendored into this repository. If you clone
or use those projects separately, their own licenses and model terms apply.

Large local assets are intentionally excluded from Git:

- external reference repositories,
- downloaded raw datasets,
- extracted frame/keyframe folders,
- model checkpoints and LoRA weights,
- RunPod training archives.

The small `.mp4` files under `outputs/` are included as demonstration outputs
from early experiments. They are useful for comparison and project history, but
they are not model weights and are not enough to reproduce a trained model by
themselves.

Before training or distributing models, check the licenses of all datasets,
base models, LoRA checkpoints, and generated media used in that workflow.
