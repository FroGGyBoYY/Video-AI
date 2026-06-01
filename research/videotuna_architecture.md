# VideoTuna Architecture Audit

Source inspected: `external_repos/VideoTuna`.

## Supported Tasks

VideoTuna is a training/fine-tuning framework that wraps several video and image generation model families.

| Task | Evidence | Notes |
| --- | --- | --- |
| Text-to-video | `scripts/inference_new.py`, `configs/001_videocrafter2/*`, `configs/008_wanvideo/*`, `configs/009_stepvideo/*` | Multiple model backends. |
| Image-to-video | `scripts/inference_new.py --mode i2v`, `configs/008_wanvideo/wan2_1_i2v_14B_480P_lora.yaml` | Uses image prompt directories and image/video datasets. |
| Video-to-video | `scripts/inference_v2v_ms.py`, `inputs/v2v/*` | Present as inference workflow. |
| Text-to-image | Flux configs and scripts | Useful as image condition generator, not the focus here. |
| Multi-keyframe / first-last | No native timeline system found | Could be added above its flow abstraction. |
| Training / fine-tuning | `scripts/train_new.py`, `videotuna/base/generation_base.py`, configs with LoRA/full fine-tuning | Strongest part of the repo for our purposes. |
| Evaluation | `eval/vbench/*`, video comparison tools | VBench integration and visual comparison utilities. |

## Main Architectural Blocks

- Unified flow abstraction: `videotuna/base/generation_base.py::GenerationBase` composes `first_stage_model`, `cond_stage_model`, optional `cond_stage_2_model`, `denoiser`, `scheduler`, and LoRA.
- Training base: `videotuna/base/train_base.py::TrainBase` inherits `pytorch_lightning.LightningModule`.
- Inference base: `videotuna/base/inference_base.py` and model-specific flows.
- Wan flow: `videotuna/flow/wanvideo.py::WanVideoModelFlow` wraps Wan T2V/I2V models into the unified flow pattern.
- Dataset pipeline: `videotuna/data/datasets.py::DatasetFromCSV`, `videotuna/data/lightningdata.py`, `videotuna/data/transforms.py`.
- CLI training: `scripts/train_new.py` loads OmegaConf, instantiates flow from config, loads checkpoints, initializes trainer/data, and calls `trainer.fit`.
- CLI inference: `scripts/inference_new.py` loads config, creates flow, loads pretrained weights/LoRA, enables VRAM management, and calls `flow.inference`.
- LoRA: `GenerationBase.instantiate_lora` uses PEFT `get_peft_model`; many configs specify `lora_config`.
- Distributed training: Lightning strategies in configs, including `deepspeed_stage_3_offload`.
- Checkpointing: `videotuna/utils/train_utils.py`, `GenerationBase.from_pretrained`, selected model checkpoint callbacks in configs.

## Data Flow

Training:

`CSV metadata -> DatasetFromCSV -> transforms/frame sampling -> Lightning DataModule -> GenerationBase components -> denoiser trainable params or LoRA params -> Lightning/DeepSpeed optimizer -> checkpoints`

Inference:

`config + prompt/image input -> model flow -> load first_stage/cond_stage/denoiser/LoRA -> model-specific inference method -> save video + metrics`

## Useful Ideas For Our Project

- Use config-driven composition, but keep our first MVP smaller than VideoTuna.
- Model adapters should have a shared interface so Wan/Hunyuan/Open-Sora can plug into the same timeline plan.
- Separate first-stage VAE, conditioning stages, denoiser, scheduler, and LoRA controls in our own interfaces.
- Dataset format can start as CSV/manifest with path, caption, fps, frames, height, width.
- For future training, LoRA should target only denoiser modules first; full fine-tuning should be a separate mode.
- Save selected components, not always monolithic checkpoints.

## Requires Deeper Inspection

- Exact training loss implementation varies per wrapped model and is delegated into model-specific code.
- Some third-party model directories are vendored; license compatibility must be checked before using anything beyond adapter execution.

## Not Borrowing Directly

- No VideoTuna source code is copied into `src`.
- We borrow the idea of a unified flow boundary, not its implementation.

