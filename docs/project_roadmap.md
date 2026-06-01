# Project Roadmap

## Where We Are

We have a working local lab:

- architecture research notes for reference video-generation projects
- timeline/keyframe planner
- legal starter dataset from Wikimedia Commons
- prepared clips, keyframes, train/val manifests
- curated prompts
- VideoTuna/Open-Sora export formats
- Wan dry-run adapter
- GPU smoke-test tooling
- training progress observer
- cloud bundle for a short paid GPU session

## Current Data

- Merged prepared examples: `27`
- Train examples: `22`
- Validation examples: `5`
- Local GPU status: no CUDA, local mode is data/dry-run only

## Next Sequence

1. Run local preflight:

```powershell
python scripts\run_local_preflight.py
```

2. Choose a GPU provider. Current recommendation: start with RunPod, use
   Vast.ai if we need the cheapest marketplace option, and use Lambda if we
   want the cleanest professional cloud. See `docs/gpu_provider_choice.md`.

3. Upload `experiments/cloud_training_bundle_with_data.zip` to a CUDA GPU machine.

4. Run the paid-session smoke checks from `docs/two_dollar_gpu_plan.md`.

5. If CUDA and first batch loading work, run the smallest VideoTuna/Wan LoRA
   batch test.

6. Download reports, samples, and any LoRA checkpoint immediately.

7. Add 10-20 modern videos from Pexels/Pixabay/local files.

8. Repeat preflight and run a slightly longer LoRA experiment.

## Not Yet

- Full training from scratch
- Large OpenVid/Panda downloads
- Multi-hour GPU runs
- Claiming we have our own foundation model

The next real milestone is modest but important: one successful tiny LoRA
checkpoint that can be attached back to the generation pipeline.
