# Training Format Exports

## Summary
- Train examples: 30
- Validation examples: 6

## Files
- `data/exports/horse_segments/videotuna/train.csv`
- `data/exports/horse_segments/opensora/train.csv`
- `data/exports/horse_segments/multikeyframe/train.jsonl`
- `data/exports/horse_segments/videotuna/val.csv`
- `data/exports/horse_segments/opensora/val.csv`
- `data/exports/horse_segments/multikeyframe/val.jsonl`

## Formats
- VideoTuna CSV: `path, caption, fps, frames, height, width` plus keyframe metadata columns.
- Open-Sora CSV: `path, text, fps, num_frames, height, width, aspect_ratio, resolution, ref`.
- Native JSONL: preserves our full multi-keyframe schema for future custom training.

## Important
These exports do not copy external repo code. They only reshape our dataset metadata.
