# Wan2.2 Architecture Audit

Source inspected: `external_repos/Wan2.2`.

## Supported Tasks

Wan2.2 is primarily an inference repository. The task registry lives in `wan/configs/__init__.py`, with concrete task configs in `wan/configs/wan_t2v_A14B.py`, `wan/configs/wan_i2v_A14B.py`, `wan/configs/wan_ti2v_5B.py`, `wan/configs/wan_animate_14B.py`, and `wan/configs/wan_s2v_14B.py`.

| Task | Evidence | Notes |
| --- | --- | --- |
| Text-to-video | `wan/text2video.py`, `generate.py --task t2v-A14B` | Uses T5 text conditioning and video latent denoising. |
| Image-to-video | `wan/image2video.py`, `generate.py --task i2v-A14B` | Requires `--image`; image is resized/cropped and encoded into conditioning latents. |
| Text-image-to-video | `wan/textimage2video.py`, `wan/configs/wan_ti2v_5B.py` | One class handles text-only and image-conditioned generation depending on image input. |
| Video editing / animation | `wan/animate.py`, `wan/modules/animate/*` | Character animation/replacement path with CLIP and optional relighting LoRA. |
| Speech/audio-to-video | `wan/speech2video.py`, `wan/modules/s2v/*` | Separate S2V model path. |
| First-last / multi-keyframe | Not found as a native timeline feature | Could be approximated externally by segmenting and stitching. Requires deeper inspection for hidden examples. |
| Training | Not present as a full training pipeline | The repo exposes inference and distributed inference utilities, not dataset/training loops. |

## Main Architectural Blocks

- CLI and orchestration: `generate.py` parses task, resolution, checkpoint, prompt extension, FSDP/sequence parallel options, and dispatches to task-specific pipeline classes.
- Text encoder: `wan/modules/t5.py` defines `T5EncoderModel` and T5 internals; task pipelines instantiate it with `config.t5_checkpoint` and `config.t5_tokenizer`.
- Tokenizer: `wan/modules/tokenizers.py` wraps Hugging Face tokenizers.
- Video VAE: `wan/modules/vae2_1.py` and `wan/modules/vae2_2.py`; `Wan2_2_VAE` wraps `WanVAE_`, `Encoder3d`, `Decoder3d`, `encode`, and `decode`.
- Denoising model: `wan/modules/model.py` defines `WanModel`, `WanAttentionBlock`, self/cross attention, RoPE over frame/height/width grids, and patchify/unpatchify.
- Scheduler/sampler: `wan/utils/fm_solvers.py` and `wan/utils/fm_solvers_unipc.py` provide `FlowDPMSolverMultistepScheduler` and `FlowUniPCMultistepScheduler`.
- Prompt extension: `wan/utils/prompt_extend.py`, `wan/utils/system_prompt.py`; supports DashScope and local Qwen prompt expansion.
- Distributed inference: `wan/distributed/fsdp.py`, `wan/distributed/sequence_parallel.py`, `wan/distributed/ulysses.py`.
- LoRA/adapters: visible in `wan/animate.py` for relighting LoRA and `wan/distributed/fsdp.py` handling `use_lora`; not a general fine-tuning stack.
- Evaluation: no dedicated evaluation pipeline found.

## Data Flow

Text-only T2V:

`prompt -> optional prompt extension -> T5EncoderModel -> random latent video noise -> WanModel denoising with flow scheduler -> Wan VAE decode -> save video`

TI2V/I2V:

`prompt + image -> image resize/crop/tensor -> image latent/masks -> T5 text context -> WanModel denoising with image condition -> Wan VAE decode -> save video`

Key implementation evidence:

- `wan/textimage2video.py::WanTI2V.__init__` creates T5, `Wan2_2_VAE`, and `WanModel`.
- `wan/textimage2video.py::WanTI2V.generate` dispatches to `t2v` or `i2v`.
- `wan/textimage2video.py::WanTI2V.t2v` computes target latent shape, text context, random noise, flow timesteps, CFG predictions, scheduler steps, and VAE decode.
- `wan/image2video.py::WanI2V.generate` follows the same shape with image conditioning and high/low noise model routing.

## Useful Ideas For Our Project

- Keep model families behind task adapters rather than importing them into our core.
- Treat TI2V as a first target for segment generation because it maps well to prompt + keyframe.
- Use a video VAE boundary explicitly: our timeline engine should plan in pixels/time, but model adapters operate in latent-friendly frame counts and resolutions.
- Snap frame counts to model requirements; Wan expects frame counts of the form `4n+1`.
- Keep prompt extension optional and external to the core timeline format.
- Plan for offload/FSDP/sequence parallel flags in adapters, but keep the MVP dry-run only.

## Not Borrowing Directly

- No Wan source code is copied into `src`.
- No Wan model internals are reimplemented in this MVP.
- Training code is not inferred from Wan because the local repo does not contain a complete training stack.

