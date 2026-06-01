# HunyuanVideo Architecture Audit

Source inspected: `external_repos/HunyuanVideo`.

## Supported Tasks

| Task | Evidence | Notes |
| --- | --- | --- |
| Text-to-video | `sample_video.py`, `hyvideo/inference.py::HunyuanVideoSampler.predict` | Main repo focus. |
| Prompt rewrite | `hyvideo/prompt_rewrite.py` | Provides prompt recaption/rewrite templates. |
| Image-to-video / multi-keyframe | Not found in this repo snapshot | The pipeline is T2V-oriented in inspected files. |
| Training | Not found as a full training loop | This repo is mainly inference/sample pipeline. |
| LoRA | Pipeline includes diffusers LoRA scale hooks, but no full local LoRA training flow found | Requires deeper inspection if newer branches add training. |
| Evaluation | `assets/PenguinVideoBenchmark.csv` | Benchmark asset exists; no full evaluator found. |

## Main Architectural Blocks

- CLI: `sample_video.py` parses args, loads `HunyuanVideoSampler`, calls `predict`, saves MP4.
- Args/config: `hyvideo/config.py` defines network, VAE, text encoder, scheduler, inference, and parallel args.
- Inference orchestrator: `hyvideo/inference.py::Inference` and `HunyuanVideoSampler`.
- Pipeline: `hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py::HunyuanVideoPipeline`, a Diffusers-style pipeline.
- Text encoders: `hyvideo/text_encoder/__init__.py::TextEncoder`; supports an LLM text encoder and CLIP-L as second encoder.
- 3D VAE: `hyvideo/vae/autoencoder_kl_causal_3d.py::AutoencoderKLCausal3D`; loader in `hyvideo/vae/__init__.py::load_vae`.
- Transformer/DiT: `hyvideo/modules/models.py::HYVideoDiffusionTransformer`, `MMDoubleStreamBlock`, `MMSingleStreamBlock`.
- Scheduler: `hyvideo/diffusion/schedulers/scheduling_flow_match_discrete.py::FlowMatchDiscreteScheduler`.
- Positional embeddings: `hyvideo/modules/posemb_layers.py`; rotary embeddings across video axes.
- Parallel inference: `hyvideo/inference.py::parallelize_transformer` integrates sequence parallel attention via xfuser.
- FP8 optimization: `hyvideo/modules/fp8_optimization.py`.

## Data Flow

`prompt -> optional rewrite outside pipeline -> TextEncoder(llm) + TextEncoder(CLIP-L) -> random video latents -> HYVideoDiffusionTransformer denoising with flow scheduler and CFG -> VAE decode -> normalized video tensor -> save_videos_grid`

Important implementation points:

- `HunyuanVideoSampler.from_pretrained` builds the transformer, loads DiT weights, loads VAE, creates text encoders, and returns a sampler.
- `HunyuanVideoSampler.load_diffusion_pipeline` constructs `HunyuanVideoPipeline` with VAE, text encoders, transformer, and scheduler.
- `HunyuanVideoPipeline.__call__` encodes prompt/negative prompt, prepares timesteps, prepares latents, runs the denoising loop, applies classifier-free guidance, calls `scheduler.step`, decodes VAE latents, and returns videos.
- `HYVideoDiffusionTransformer.forward` patch-embeds latent video, projects text, applies double-stream multimodal blocks, merges into single-stream blocks, final-layers and unpatchifies.

## Useful Ideas For Our Project

- Keep dual text conditioning available in our interfaces: sequence embeddings plus pooled/vector embeddings.
- Use prompt rewrite as a separate director-layer tool, not as a mandatory model concern.
- Model CPU offload order and VAE tiling should be adapter-level options.
- A timeline planner can feed Hunyuan later as text-only fallback for segments with no keyframe image.
- The transformer block separation into double-stream multimodal blocks and single-stream fused blocks is a useful conceptual pattern.

## Not Borrowing Directly

- No HunyuanVideo code is copied into `src`.
- The MVP does not implement the transformer, VAE, or text encoders; it defines interfaces and adapter boundaries only.

