# Training Format Exports

## Summary
- Train examples: 5
- Validation examples: 1

## Files
- `data/exports/horse_v2/videotuna/train.csv`
- `data/exports/horse_v2/opensora/train.csv`
- `data/exports/horse_v2/multikeyframe/train.jsonl`
- `data/exports/horse_v2/videotuna/val.csv`
- `data/exports/horse_v2/opensora/val.csv`
- `data/exports/horse_v2/multikeyframe/val.jsonl`

## Formats
- VideoTuna CSV: `path, caption, fps, frames, height, width` plus keyframe metadata columns.
- Open-Sora CSV: `path, text, fps, num_frames, height, width, aspect_ratio, resolution, ref`.
- Native JSONL: preserves our full multi-keyframe schema for future custom training.

## Important
These exports do not copy external repo code. They only reshape our dataset metadata.
