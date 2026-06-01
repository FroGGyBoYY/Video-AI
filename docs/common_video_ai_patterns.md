# Common Video AI Patterns

This file summarizes patterns that appeared in at least two inspected projects.

## 1. General Video Diffusion Shape

Most systems split generation into:

```text
condition inputs -> latent video noise -> denoising model -> scheduler steps -> VAE decode -> video
```

Wan2.2, Open-Sora, and HunyuanVideo all use this high-level shape.

## 2. Why A Video VAE Exists

Video pixels are too large for direct diffusion at useful resolutions and durations. A VAE compresses frames into a smaller latent tensor. Wan, Open-Sora, and HunyuanVideo all expose explicit VAE components.

## 3. Why Generation Runs In Latent Space

Latent generation reduces memory and compute, makes high resolution possible, and lets the denoiser work on a compact spatiotemporal representation. The tradeoff is that the VAE becomes a quality bottleneck.

## 4. Text Conditioning

Common pattern:

```text
prompt -> tokenizer -> frozen text encoder -> hidden states/vector -> cross attention or modulation
```

Wan uses T5-style text conditioning. Open-Sora uses T5 plus CLIP-style vectors. HunyuanVideo uses an LLM encoder plus CLIP-L.

## 5. Image Conditioning

Image/video references usually become one of:

- latent masks
- conditional latent channels
- first/last-frame replacement
- extra image encoder features

Wan I2V/TI2V and Open-Sora I2V/loop conditioning are the most useful references for our multi-keyframe planner.

## 6. Temporal Consistency

Temporal consistency appears through:

- 3D/causal VAE compression
- temporal position embeddings or RoPE
- video latent tensors with explicit time axis
- attention over frame/height/width tokens
- reference frame conditioning

## 7. Training Loop

Common training shape:

```text
video/caption dataset
  -> frame sampling and transforms
  -> VAE encode or cached latents
  -> text encode or cached text
  -> noise/timestep sampling
  -> denoiser forward
  -> MSE velocity/noise loss
  -> optimizer/scheduler
  -> checkpoint and validation samples
```

VideoTuna and Open-Sora provide the clearest training references.

## 8. Inference Loop

Common inference shape:

```text
parse config
  -> load VAE/text encoder/denoiser/scheduler
  -> encode prompt and references
  -> initialize random latents
  -> loop over timesteps
  -> apply CFG
  -> scheduler step
  -> decode latents
  -> save video
```

Wan, Open-Sora, and HunyuanVideo all follow this pattern.

## 9. LoRA

LoRA usually targets attention and MLP projection layers in the denoiser, while VAE and text encoders stay frozen. VideoTuna and Open-Sora show PEFT-based LoRA integration.

## 10. Multi-GPU Training/Inference

Common tools and concepts:

- FSDP or DeepSpeed for sharded training
- ColossalAI booster in Open-Sora
- sequence parallel attention for long video tokens
- CPU offload for memory-limited inference
- bf16/fp16 mixed precision

## 11. Ideas We Take

- Explicit VAE/text/denoiser/scheduler interfaces
- Adapter boundary for external models
- Timeline-first planning owned by our project
- Segment-based keyframe control
- Dry-run commands before expensive inference
- LoRA-first future fine-tuning
- Dataset manifest and cached-latent plan

## 12. Ideas We Do Not Take Yet

- Training a foundation model
- Reimplementing a 3D VAE
- Reimplementing Wan/Open-Sora/Hunyuan transformers
- Distributed training
- Full evaluation automation
- Prompt rewrite as a mandatory step

These are deferred because the first useful milestone is:

```text
prompt + keyframes + timeline -> generation_plan.json -> adapter commands
```

