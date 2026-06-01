# Horse LoRA Quality Report

## Available Local Results

| Run | Purpose | Local video |
| --- | --- | --- |
| Base model | No LoRA baseline | `outputs/runpod_inference_base_no_lora/prompt-0001-base-no-lora.mp4` |
| LoRA 20 | First tiny LoRA test | `outputs/runpod_inference_lora_20steps/prompt-0001-lora-20steps.mp4` |
| LoRA 100 | Longer generic LoRA test | `outputs/runpod_inference_lora_100steps/prompt-0001-lora-100steps.mp4` |
| Horse 300 | First horse-focused LoRA | `outputs/runpod_inference_lora_horse_300steps/prompt-0001-lora-horse-300steps.mp4` |
| Horse wide 600 | Wider horse anatomy dataset | `outputs/runpod_inference_lora_horse_wide_600steps/prompt-0001-lora-horse-wide-600steps.mp4` |
| Horse segments 1000 | Multi-segment refined horse dataset | `outputs/runpod_inference_lora_horse_segments_1000steps/prompt-0001-lora-horse-segments-1000steps.mp4` |

## Human Rating So Far

The saved human rating chose `horse-wide-600` as the best previous result. Its
strengths were realism and camera movement. Its main weakness was still
`extra_legs`.

The new `horse-segments-1000` sample has not been rated yet. It should be
compared directly against `horse-wide-600`.

## What To Check By Eye

- Does the horse keep exactly four visible legs most of the time?
- Is the motion natural, or does it smear/flicker?
- Does the camera move smoothly?
- Does the video follow the prompt?
- Is it better than `horse-wide-600`, not just different?

## Recommended Decision

If `horse-segments-1000` is better, use it as the new base LoRA for the next GPU
session. If it is worse, keep `horse-wide-600` and improve dataset captions
before spending more GPU money.
