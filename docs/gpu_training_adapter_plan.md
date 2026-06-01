# GPU Training Adapter Plan

## Goal

Use our local dataset and timeline system as the source of truth, then export
simple external formats for training repos.

```text
our train_multikeyframe.jsonl
-> VideoTuna CSV
-> Open-Sora CSV
-> native multi-keyframe JSONL
```

## Why Export Instead Of Rewriting Their Training Code

VideoTuna and Open-Sora already have heavy training loops, model loading,
distributed training, LoRA support, checkpointing, and validation plumbing. The
budget path is to adapt our data into their expected formats first.

We keep our original schema because external repos usually flatten video data
into `path + caption/text`. Our project needs more:

- multiple keyframes
- keyframe roles and times
- source license metadata
- negative prompt
- timeline segmentation

## VideoTuna First Path

Relevant local references:

- `external_repos/VideoTuna/videotuna/data/datasets.py`
- `external_repos/VideoTuna/configs/008_wanvideo/wan2_1_t2v_14B_lora.yaml`
- `external_repos/VideoTuna/scripts/train_new.py`

VideoTuna `DatasetFromCSV` expects at minimum:

```text
path, caption
```

It can also consume:

```text
path, caption, fps, frames, height, width
```

Our exporter writes:

```text
data/exports/videotuna/train.csv
data/exports/videotuna/val.csv
```

Extra keyframe/license columns are kept for traceability. VideoTuna will ignore
unknown columns in the plain T2V dataset path.

## Open-Sora First Path

Relevant local references:

- `external_repos/Open-Sora/opensora/datasets/datasets.py`
- `external_repos/Open-Sora/configs/diffusion/train/stage1.py`
- `external_repos/Open-Sora/configs/diffusion/train/stage1_i2v.py`
- `external_repos/Open-Sora/scripts/diffusion/train.py`

Open-Sora `VideoTextDataset` expects a CSV/Parquet with `path` and usually
`text`. For image/video conditioning, its inference path also understands a
`ref` column.

Our exporter writes:

```text
data/exports/opensora/train.csv
data/exports/opensora/val.csv
```

Columns include:

```text
path, text, fps, num_frames, height, width, aspect_ratio, resolution, ref, name, neg
```

`ref` stores semicolon-separated keyframes. This is suitable for experimenting
with I2V-style conditioning, but real multi-keyframe training will eventually
need a custom dataset class or adapter inside our own code.

## Recommended Order

1. Keep growing the local dataset.
2. Export formats with `scripts/export_training_formats.py`.
3. Run `scripts/build_gpu_training_commands.py`.
4. Upload `cloud_training_bundle_with_data.zip` to a GPU machine.
5. Try VideoTuna Wan LoRA first.
6. Try Open-Sora I2V/stage config second.
7. If both flatten too much keyframe information, implement our own training
   dataset class using the native multi-keyframe JSONL.
