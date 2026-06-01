# Our Video AI Architecture

This project is not a clone of Wan, VideoTuna, Open-Sora, or HunyuanVideo. It is an original multi-keyframe director layer that can call external model families through adapters.

## 1. User Layer

- Text prompt
- Negative prompt
- Keyframes
- Timeline metadata
- Style, camera, motion, lighting, subject lock, transition controls

## 2. Director Layer

- `src/timeline/parser.py`: timeline config parser
- `src/timeline/validator.py`: schema, time range, overlap, gap, and file checks
- `src/timeline/segmenter.py`: keyframe-anchored segment planning
- `src/models/conditioning.py`: condition bundle creation

## 3. Model Layer

- `src/models/base.py::BaseTextEncoder`
- `src/models/base.py::BaseVideoVAE`
- `src/models/base.py::BaseDenoiser`
- `src/models/base.py::BaseScheduler`
- `src/models/base.py::BaseVideoModel`
- `src/models/lora.py::LoRAConfig`

These are interfaces only. Heavy ML is intentionally absent from the MVP.

## 4. Adapter Layer

- `src/adapters/base.py::BaseModelAdapter`
- `src/adapters/wan_adapter.py::WanAdapter`
- Future adapters: HunyuanVideo, Open-Sora, VideoTuna

Adapters are allowed to call external repositories, but core code should not import or copy their internals.

## 5. Training Layer

- Dataset manifests
- Clip/frame sampling
- Caption and metadata loading
- LoRA-first training mode
- Validation samples
- Checkpoint manager

Current files are placeholders in `src/data` and `src/training`.

## 6. Inference Layer

- `src/inference/pipeline.py::TimelinePlanningPipeline`
- `src/inference/generate_segment.py`
- `src/inference/stitcher.py`
- `src/inference/postprocess.py`

The current MVP writes a plan and report. Later versions will execute adapters, smooth transitions, stitch clips, and export final video.

## 7. Evaluation Layer

- Prompt adherence
- Keyframe adherence
- Subject consistency
- Motion smoothness
- Temporal flicker
- Human rating

Current placeholders are in `src/evaluation`.

## Target End-to-End Flow

```text
User Input
  |
  |-- text prompt
  |-- keyframes
  |-- timeline metadata
  |-- negative prompt
  |-- style/camera/motion settings
  v

Timeline Parser
  |
  v

Segment Planner
  |
  |-- segment 1: keyframe A -> keyframe B
  |-- segment 2: keyframe B -> keyframe C
  |-- segment 3: keyframe C -> tail
  v

Conditioning Builder
  |
  |-- text condition
  |-- image condition
  |-- time condition
  |-- camera/style/motion condition
  |-- subject lock condition
  v

Model Adapter
  |
  |-- WanAdapter dry-run now
  |-- Hunyuan/Open-Sora/VideoTuna later
  v

Segment Outputs
  |
  v

Transition Smoother
  |
  v

Video Stitcher
  |
  v

Final Video
```

## MVP Status

Implemented now:

- Timeline parser and validator
- Segment planner
- Generation plan JSON
- Markdown report
- Abstract model interfaces
- WanAdapter command dry-run

Not implemented yet:

- Real neural inference execution
- Video stitching
- Training/fine-tuning
- Evaluation metrics

