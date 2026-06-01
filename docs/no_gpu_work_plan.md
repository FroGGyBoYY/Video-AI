# No-GPU Work Plan

This project can still move forward without RunPod. GPU time is only needed for
heavy training and generation. Everything below can be done locally.

## What We Can Do Now

1. Review generated videos and collect human ratings.
2. Compare checkpoints: base, 20-step LoRA, 100-step LoRA, horse 300, horse wide
   600, and horse segments 1000.
3. Improve prompts and negative prompts for the next generation batch.
4. Clean and expand the horse dataset manifest without downloading huge files.
5. Prepare the next RunPod bundle and exact commands before paying again.
6. Build evaluation reports: anatomy, motion, camera, flicker, prompt match.
7. Design the next training recipe while offline.

## Current Best Guess

The previous best rated sample was `horse-wide-600`, but it still had the
`extra_legs` issue. The new `horse-segments-1000` checkpoint is the next sample
to rate against it.

## Next Paid GPU Session

When RunPod is available again, do not start with more training immediately.
First generate 3 to 5 samples from `horse-segments-1000` using different seeds.
If it beats `horse-wide-600`, continue from it. If not, keep `horse-wide-600` as
the base and improve the dataset captions before training again.

## Budget Rule

Spend GPU money only on:

- generation batches used for direct comparison,
- short LoRA continuation runs,
- final longer samples after a checkpoint has passed review.

Do local prep first, then GPU.
