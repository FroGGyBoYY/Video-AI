# Training Format Exports

## Summary
- Train examples: 22
- Validation examples: 5

## Files
- `data/exports/videotuna/train.csv`
- `data/exports/opensora/train.csv`
- `data/exports/multikeyframe/train.jsonl`
- `data/exports/videotuna/val.csv`
- `data/exports/opensora/val.csv`
- `data/exports/multikeyframe/val.jsonl`

## Formats
- VideoTuna CSV: `path, caption, fps, frames, height, width` plus keyframe metadata columns.
- Open-Sora CSV: `path, text, fps, num_frames, height, width, aspect_ratio, resolution, ref`.
- Native JSONL: preserves our full multi-keyframe schema for future custom training.

## Important
These exports do not copy external repo code. They only reshape our dataset metadata.
