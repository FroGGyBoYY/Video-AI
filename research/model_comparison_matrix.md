# Model Comparison Matrix

| Project | Best for | Architecture style | Training support | Inference support | Keyframe support | Dataset pipeline | What we should borrow conceptually |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wan2.2 | Practical T2V/I2V/TI2V inference and Wan VAE/DiT patterns | T5 text encoder + video VAE + Wan transformer + flow scheduler | Not a full training repo in inspected files | Strong CLI via `generate.py` and task pipelines | No native multi-keyframe timeline found | Minimal; no full dataset loader found | Task adapters, TI2V segment generation, frame-count/resolution constraints, prompt extension boundary |
| VideoTuna | Training/fine-tuning orchestration across model families | Config-driven `GenerationBase` with first stage, cond stages, denoiser, scheduler, LoRA | Strong Lightning/DeepSpeed/LoRA configs | Unified inference scripts and model flows | No native timeline found | CSV dataset, transforms, Lightning data modules | Unified flow interfaces, LoRA-first fine-tuning, selected checkpoint saving, experiment config style |
| Open-Sora | Full research pipeline for data, training, inference, VAE, MMDiT | Registry + MMDiT + T5/CLIP + 3D/causal VAE + rectified/flow sampling | Strong diffusion and VAE training loops | Strong inference with typed sampling options | Partial: head/tail/loop reference conditioning | Strong text/video/cached datasets and bucketed dataloading | Typed sampling options, reference conditioning modes, cached latents/text, bucketed mixed-resolution training |
| HunyuanVideo | Foundation-model scale T2V inference architecture | LLM + CLIP text encoders, 3D VAE, multimodal DiT, flow scheduler | Not present in inspected repo | Strong Diffusers-style pipeline | No native multi-keyframe found | No full training dataset pipeline found | Dual text encoders, prompt rewrite, 3D VAE tiling, sequence-parallel inference, double/single stream transformer concept |

## Cross-Project Takeaway

The stable common shape is:

`prompt/reference media -> text/image conditioning -> latent video noise -> transformer denoiser -> scheduler loop -> VAE decode -> video output`

Our original architecture should own the timeline, keyframe semantics, segment planning, condition schema, adapter boundaries, report/evaluation, and later training control. External repositories stay outside `src` and are called through adapters.

