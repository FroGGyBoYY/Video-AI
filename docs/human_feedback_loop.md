# Human Feedback Loop

This is the first lightweight version of the "carrot and stick" loop for our
video model work.

## Why This Exists

Fine-tuning on videos teaches the model patterns from examples. Human feedback
teaches the project which generations are actually preferable for a prompt.

For our horse experiments, this matters because a video can look more cinematic
but still fail anatomy. A rating record lets us say:

- this candidate is best overall
- this candidate has extra legs
- this candidate has better camera motion
- this candidate follows the prompt poorly

## Current MVP

Run:

```bash
python scripts/rate_videos.py
```

Open:

```text
http://127.0.0.1:7860
```

The UI scans generated videos in `outputs/runpod_inference*`, shows them side by
side, and writes ratings to:

```text
data/feedback/video_ratings.jsonl
```

## Rating Schema

Each line is a JSON record:

```json
{
  "timestamp": "2026-05-21T00:00:00+0700",
  "schema_version": 1,
  "task": "text-to-video-human-preference",
  "prompt": "A realistic cinematic horse...",
  "winner": "horse-wide-600",
  "ranking": [
    {"id": "horse-wide-600", "label": "Horse wide LoRA 600 steps", "rank": 1}
  ],
  "tags": {
    "horse-wide-600": ["best", "realistic", "camera_good"],
    "base-no-lora": ["extra_legs", "bad_anatomy"]
  },
  "scores": {
    "horse-wide-600": 5,
    "base-no-lora": 1
  },
  "notes": "Best camera, still needs cleaner legs."
}
```

## How This Becomes Training Later

Phase 1 is just collection:

```text
prompt + generated candidates + human ranking -> video_ratings.jsonl
```

Phase 2 can use this for automatic reports:

```text
which LoRA wins most often
which defects appear most often
which prompts still fail
```

Phase 3 can become a preference dataset:

```text
prompt + chosen video + rejected video -> DPO/reward-model training data
```

That is the real "reward" loop. We do not need to build it before we have enough
human ratings.
