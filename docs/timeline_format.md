# Timeline Format

The timeline format describes what the user wants. It does not describe model internals.

## Required Sections

```yaml
project:
  name: horse_test
  duration_sec: 6
  fps: 24
  width: 1280
  height: 720

global_prompt: >
  cinematic realistic horse running through a green valley

negative_prompt: >
  distorted anatomy, flickering, low quality

keyframes:
  - id: kf_001
    image_path: data/keyframes/horse_001.png
    start_sec: 0.0
    end_sec: 1.0
    prompt: horse standing calmly
    strength: 0.9
    lock_subject: true

generation:
  mode: multi_keyframe
  base_model: wan_adapter
  seed: 12345
  guidance_scale: 6.0
  motion_strength: 0.7
  transition_smoothness: 0.8
```

## Semantics

- `project.duration_sec`: final video length.
- `project.fps`: target output FPS.
- `global_prompt`: shared prompt for every segment.
- `negative_prompt`: shared negative prompt for adapters that support it.
- `keyframes[].start_sec`: time anchor used by the segment planner.
- `keyframes[].end_sec`: influence range for validation and future conditioning.
- `keyframes[].strength`: adapter-facing keyframe influence value.
- `keyframes[].lock_subject`: hint for subject consistency.
- `generation.base_model`: adapter name, initially `wan_adapter`.

## Current Segment Policy

The MVP uses keyframe starts as segment boundaries:

```text
kf_001.start -> kf_002.start
kf_002.start -> kf_003.start
kf_003.start -> project.duration_sec
```

If the first keyframe starts after zero, the planner creates a pre-roll segment.

## Validation Warnings

The planner warns about:

- Missing keyframe files
- Overlapping keyframe time ranges
- Empty gaps between keyframe influence ranges
- Empty prompts
- Suspicious keyframe strength values

Warnings do not stop planning. Structural errors do.

