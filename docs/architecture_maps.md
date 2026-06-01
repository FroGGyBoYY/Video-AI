# Architecture Maps

These maps summarize the data flow observed in the reference repositories and the target flow for this project.

## Wan2.2

```text
Input
  -> prompt and optional image
  -> generate.py argument validation and optional prompt extension
  -> T5EncoderModel text embeddings
  -> optional image preprocessing and image latent/mask conditioning
  -> random latent video noise sized by VAE stride and patch size
  -> WanModel denoising transformer
  -> FlowUniPC or FlowDPM scheduler loop
  -> Wan VAE decode
  -> save_video output
```

Key files:

- `external_repos/Wan2.2/generate.py`
- `external_repos/Wan2.2/wan/text2video.py`
- `external_repos/Wan2.2/wan/image2video.py`
- `external_repos/Wan2.2/wan/textimage2video.py`
- `external_repos/Wan2.2/wan/modules/model.py`
- `external_repos/Wan2.2/wan/modules/vae2_2.py`
- `external_repos/Wan2.2/wan/modules/t5.py`
- `external_repos/Wan2.2/wan/utils/fm_solvers*.py`

## VideoTuna

```text
Input
  -> YAML/OmegaConf experiment config
  -> instantiate GenerationBase flow
  -> instantiate first_stage VAE, cond stages, denoiser, scheduler, LoRA
  -> DatasetFromCSV and Lightning DataModule for training
  -> Lightning/DeepSpeed trainer
  -> checkpoints and validation samples

Inference
  -> config + prompt/image/video input
  -> model-family flow
  -> load pretrained weights and optional LoRA
  -> model-specific sampling
  -> save videos and metrics
```

Key files:

- `external_repos/VideoTuna/scripts/train_new.py`
- `external_repos/VideoTuna/scripts/inference_new.py`
- `external_repos/VideoTuna/videotuna/base/generation_base.py`
- `external_repos/VideoTuna/videotuna/data/datasets.py`
- `external_repos/VideoTuna/videotuna/flow/wanvideo.py`
- `external_repos/VideoTuna/configs/008_wanvideo/*`

## Open-Sora

```text
Input
  -> prompt CSV or prompt args, optional reference images/video
  -> dataset and dataloader
  -> SamplingOption
  -> prepare_models: MMDiT, VAE, T5, CLIP
  -> prepare_api
  -> random latent video noise
  -> optional reference condition masks/latents
  -> T5/CLIP text conditioning
  -> denoising loop over flow timesteps
  -> unpack latents
  -> VAE decode
  -> postprocess and save
```

Training:

```text
VideoTextDataset/CachedVideoTextDataset
  -> bucketed dataloader
  -> VAE encode or cached video latents
  -> T5/CLIP encode or cached text
  -> MMDiT forward
  -> MSE target velocity/noise loss
  -> optimizer/lr scheduler/ColossalAI
  -> checkpoint and optional EMA/LoRA
```

Key files:

- `external_repos/Open-Sora/scripts/diffusion/train.py`
- `external_repos/Open-Sora/scripts/diffusion/inference.py`
- `external_repos/Open-Sora/opensora/utils/sampling.py`
- `external_repos/Open-Sora/opensora/models/mmdit/model.py`
- `external_repos/Open-Sora/opensora/models/text/conditioner.py`
- `external_repos/Open-Sora/opensora/datasets/datasets.py`

## HunyuanVideo

```text
Input
  -> sample_video.py CLI prompt and dimensions
  -> HunyuanVideoSampler.from_pretrained
  -> load DiT transformer, 3D VAE, LLM text encoder, CLIP text encoder
  -> HunyuanVideoPipeline
  -> encode prompt and negative prompt
  -> random video latents
  -> FlowMatchDiscreteScheduler timesteps
  -> HYVideoDiffusionTransformer denoising loop with CFG
  -> VAE decode with optional tiling
  -> normalized video tensor
  -> save_videos_grid
```

Key files:

- `external_repos/HunyuanVideo/sample_video.py`
- `external_repos/HunyuanVideo/hyvideo/inference.py`
- `external_repos/HunyuanVideo/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py`
- `external_repos/HunyuanVideo/hyvideo/modules/models.py`
- `external_repos/HunyuanVideo/hyvideo/text_encoder/__init__.py`
- `external_repos/HunyuanVideo/hyvideo/vae/autoencoder_kl_causal_3d.py`
- `external_repos/HunyuanVideo/hyvideo/diffusion/schedulers/scheduling_flow_match_discrete.py`

## Our Target Architecture

```text
User Input
  -> prompt, negative prompt, keyframes, timeline metadata
  -> Timeline Parser
  -> Timeline Validator
  -> Segment Planner
  -> Conditioning Builder
  -> Model Adapter, initially WanAdapter dry-run
  -> per-segment generated videos
  -> transition smoother
  -> stitcher
  -> final video
```

The current MVP stops at:

```text
timeline.yaml -> generation_plan.json + report.md -> Wan dry-run commands
```

