# Open-Sora Architecture Audit

Source inspected: `external_repos/Open-Sora`.

## Supported Tasks

| Task | Evidence | Notes |
| --- | --- | --- |
| Text-to-video | `scripts/diffusion/inference.py`, `configs/diffusion/inference/*.py` | Main inference path. |
| Image-to-video | `opensora/utils/sampling.py::I2VDenoiser`, `collect_references_batch`, `cond_type` handling | Supports reference-conditioned video. |
| Text-to-image-to-video | `configs/diffusion/inference/t2i2v_*.py`, `use_t2i2v` in inference script | Generates image condition before video. |
| Video-to-video / loop-like conditioning | `cond_type` paths such as `i2v_head`, `i2v_tail`, `i2v_loop` | First/last or loop conditioning is conceptually close to keyframes. |
| Training | `scripts/diffusion/train.py`, `scripts/vae/train.py` | Full diffusion and VAE training loops. |
| Fine-tuning/LoRA | `scripts/diffusion/train.py` uses PEFT `LoraConfig` and `booster.enable_lora` | Good reference for future LoRA mode. |
| Evaluation | No single evaluation CLI found in inspected files | Reports and docs exist; metrics require deeper inspection. |

## Main Architectural Blocks

- Registry/config: `opensora/registry.py`, `opensora/utils/config.py`.
- Diffusion training: `scripts/diffusion/train.py`.
- VAE training: `scripts/vae/train.py`.
- MMDiT backbone: `opensora/models/mmdit/model.py::MMDiTModel`, with double-stream and single-stream blocks in `opensora/models/mmdit/layers.py`.
- Text conditioning: `opensora/models/text/conditioner.py::HFEmbedder`; supports T5 and CLIP style encoders.
- Video VAE: `opensora/models/hunyuan_vae/autoencoder_kl_causal_3d.py::AutoencoderKLCausal3D`, `opensora/models/dc_ae/*`, and VAE configs.
- Dataset: `opensora/datasets/datasets.py::TextDataset`, `VideoTextDataset`, `CachedVideoTextDataset`; dataloader/bucketing in `opensora/datasets/dataloader.py`, `bucket.py`, `aspect.py`.
- Sampling: `opensora/utils/sampling.py` with `SamplingOption`, denoisers, timestep schedule, noise creation, pack/unpack, `prepare_models`, and `prepare_api`.
- Visual conditioning: `opensora/utils/train.py::prepare_visual_condition_uncausal`, `prepare_visual_condition_causal`, and inference helpers in `opensora/utils/inference.py`.
- Distributed training: ColossalAI plugin setup in `opensora/utils/train.py`; MMDiT policy in `opensora/models/mmdit/distributed.py`.
- Checkpoints: `opensora/utils/ckpt.py`.

## Data Flow

Training:

`video/text dataset -> bucketed dataloader -> optional VAE encode -> T5/CLIP encode -> noisy latents x_t + target velocity -> MMDiT forward -> MSE loss -> optimizer/ColossalAI booster -> checkpoint/EMA/LoRA`

Inference:

`prompt/ref images -> dataset row -> prepare_models -> SamplingOption -> noise tensor -> T5/CLIP embeddings -> optional reference masks/latents -> denoising loop -> unpack latents -> VAE decode -> process_and_save`

## Useful Ideas For Our Project

- Treat sampling options as a typed object separate from model config.
- Keep reference conditioning explicit: `i2v_head`, `i2v_tail`, and `i2v_loop` map naturally to keyframe anchors.
- Cache latents/text embeddings in later training stages to reduce cost.
- Use bucketed data loading for mixed duration/resolution training.
- Keep VAE training separate from diffusion model training.
- Use flow matching / rectified-flow style schedules as a first-class scheduler interface.

## Requires Deeper Inspection

- Exact dataset manifest expectations differ across configs and preprocessing scripts.
- Some VAE implementations are modified from other projects; license and provenance must be tracked before reuse.

## Not Borrowing Directly

- No Open-Sora source code is copied into `src`.
- We borrow the ideas of typed sampling options, reference conditioning, and cached dataset stages.

