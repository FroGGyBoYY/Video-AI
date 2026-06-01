# Code Index

This file indexes the inspected reference repositories. Paths are local to `external_repos`.

## Wan2.2

Important directories:

- `Wan2.2/wan/modules`: T5, VAE, transformer, attention, animate/S2V modules.
- `Wan2.2/wan/configs`: task model configs.
- `Wan2.2/wan/utils`: prompt extension, flow solvers, video utils.
- `Wan2.2/wan/distributed`: FSDP, sequence parallel, Ulysses helpers.

Important files/classes/functions:

- `generate.py`: CLI, arg validation, prompt extension setup, task dispatch.
- `wan/text2video.py::WanT2V`: text-to-video pipeline.
- `wan/image2video.py::WanI2V`: image-to-video pipeline.
- `wan/textimage2video.py::WanTI2V`: text/image-to-video and text-only path for TI2V-5B.
- `wan/modules/model.py::WanModel`: denoising transformer.
- `wan/modules/model.py::WanAttentionBlock`, `WanSelfAttention`, `WanCrossAttention`: attention core.
- `wan/modules/vae2_2.py::Wan2_2_VAE`, `WanVAE_`, `Encoder3d`, `Decoder3d`: video autoencoder.
- `wan/modules/t5.py::T5EncoderModel`: frozen text encoder wrapper.
- `wan/utils/fm_solvers.py::FlowDPMSolverMultistepScheduler`: flow DPM scheduler.
- `wan/utils/fm_solvers_unipc.py::FlowUniPCMultistepScheduler`: UniPC flow scheduler.
- `wan/utils/prompt_extend.py::PromptExpander`: prompt extension boundary.

## VideoTuna

Important directories:

- `VideoTuna/videotuna/base`: base abstractions for model, train, inference, generation.
- `VideoTuna/videotuna/flow`: model-family flows.
- `VideoTuna/videotuna/data`: dataset and transforms.
- `VideoTuna/configs`: model-specific train/inference configs.
- `VideoTuna/scripts`: train/inference CLIs.
- `VideoTuna/eval/vbench`: VBench assets/utilities.

Important files/classes/functions:

- `scripts/train_new.py`: config load, flow instantiate, checkpoint load, trainer fit.
- `scripts/inference_new.py`: config load, flow instantiate, checkpoint/LoRA load, inference call.
- `videotuna/base/generation_base.py::GenerationBase`: first stage, cond stage, denoiser, scheduler, LoRA composition.
- `videotuna/base/train_base.py::TrainBase`: LightningModule skeleton.
- `videotuna/data/datasets.py::DatasetFromCSV`: video/image CSV dataset.
- `videotuna/flow/wanvideo.py::WanVideoModelFlow`: Wan wrapper flow.
- `configs/008_wanvideo/*_lora.yaml`: Wan LoRA/full fine-tuning configs.
- `configs/007_hunyuanvideo/*`: Hunyuan configs.
- `configs/009_stepvideo/*`: StepVideo configs.

## Open-Sora

Important directories:

- `Open-Sora/opensora/models/mmdit`: MMDiT backbone.
- `Open-Sora/opensora/models/hunyuan_vae`: causal 3D VAE.
- `Open-Sora/opensora/models/dc_ae`: high-compression autoencoder.
- `Open-Sora/opensora/models/text`: text conditioning.
- `Open-Sora/opensora/datasets`: datasets, video readers, bucketed dataloaders.
- `Open-Sora/scripts/diffusion`: diffusion train/inference scripts.
- `Open-Sora/scripts/vae`: VAE train/inference scripts.

Important files/classes/functions:

- `scripts/diffusion/train.py`: full diffusion training loop, LoRA, ColossalAI booster.
- `scripts/diffusion/inference.py`: prompt/ref dataset, model prep, sampling API, save output.
- `scripts/vae/train.py`: VAE reconstruction/adversarial training loop.
- `opensora/models/mmdit/model.py::MMDiTModel`: multimodal DiT denoiser.
- `opensora/models/text/conditioner.py::HFEmbedder`: T5/CLIP text encoder wrapper.
- `opensora/models/hunyuan_vae/autoencoder_kl_causal_3d.py::AutoencoderKLCausal3D`: causal 3D VAE.
- `opensora/utils/sampling.py::SamplingOption`: typed inference settings.
- `opensora/utils/sampling.py::I2VDenoiser`, `DistilledDenoiser`: denoising strategies.
- `opensora/utils/sampling.py::prepare_api`: inference API closure.
- `opensora/datasets/datasets.py::VideoTextDataset`, `CachedVideoTextDataset`: training data formats.
- `opensora/utils/train.py::prepare_visual_condition_*`: visual/reference conditioning.

## HunyuanVideo

Important directories:

- `HunyuanVideo/hyvideo/modules`: transformer blocks, attention, embeddings, FP8 optimization.
- `HunyuanVideo/hyvideo/vae`: causal 3D VAE loader and model.
- `HunyuanVideo/hyvideo/text_encoder`: LLM/CLIP text encoder wrapper.
- `HunyuanVideo/hyvideo/diffusion`: pipeline and scheduler.

Important files/classes/functions:

- `sample_video.py`: CLI entry point.
- `hyvideo/config.py`: network, VAE, text encoder, scheduler, inference args.
- `hyvideo/inference.py::HunyuanVideoSampler`: model loading and prediction.
- `hyvideo/inference.py::parallelize_transformer`: sequence-parallel inference wrapper.
- `hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py::HunyuanVideoPipeline`: Diffusers-style denoising pipeline.
- `hyvideo/diffusion/schedulers/scheduling_flow_match_discrete.py::FlowMatchDiscreteScheduler`: Euler flow matching scheduler.
- `hyvideo/modules/models.py::HYVideoDiffusionTransformer`: multimodal DiT backbone.
- `hyvideo/modules/models.py::MMDoubleStreamBlock`, `MMSingleStreamBlock`: multimodal transformer blocks.
- `hyvideo/text_encoder/__init__.py::TextEncoder`: tokenizer/text encoder wrapper.
- `hyvideo/vae/__init__.py::load_vae`: VAE loader.
- `hyvideo/vae/autoencoder_kl_causal_3d.py::AutoencoderKLCausal3D`: encode/decode video latents.
- `hyvideo/prompt_rewrite.py`: prompt rewrite templates.

