# Data Sources For The Budget Video AI Lab

## First Source: Wikimedia Commons

Wikimedia Commons is useful for our first tiny dataset because files are
downloadable through the MediaWiki API and file pages expose machine-readable
metadata such as author, attribution, license name, and license URL.

We use it for:

- small legal smoke-test videos
- captions from file descriptions
- keyframe extraction tests
- timeline generation tests

We store attribution metadata in `data/manifests/*.jsonl`. Do not strip this
metadata from generated reports or future dataset exports.

## Research Source: OpenVid-1M

OpenVid-1M is a much better match for text-to-video training, but it is huge.
Its Hugging Face card lists about 1.45M rows and about 12.4 TB total file size.
The videos are distributed as large ZIP parts, so it is not a good first
download target for this computer.

Use OpenVid later when:

- the local data tools are stable
- we have a remote machine or cloud storage
- we can download only a carefully selected shard

## Optional Modern Sources

For newer-looking footage, use the dedicated stock/local pipeline in
`docs/modern_video_sources.md`.

- Pexels: official API, requires `PEXELS_API_KEY`.
- Pixabay: official API, requires `PIXABAY_API_KEY`.
- Local files: put legal videos in `data/local_videos`.

Keep these sources in separate raw/prepared manifests first, then merge with
`scripts/merge_prepared_manifests.py`.

## Local Safety Rules

- Keep at least 100 GB free on disk.
- Start with 5-50 clips, not thousands.
- Store raw videos, prepared short clips, keyframes, captions, and license data.
- Avoid saving every frame of every video.
- Treat Commons, OpenVid, and any other dataset license as part of the data.

## Pipeline

```text
Wikimedia Commons API
Pexels/Pixabay/local videos
-> raw licensed videos
-> raw manifest with attribution
-> short normalized MP4 clips
-> start/middle/end keyframes
-> generated timeline YAML files
-> generation_plan.json
-> model adapter dry run
```

## One-Command Local Cycle

Use this for slow, incremental growth:

```powershell
python scripts\run_data_cycle.py --max-videos 10 --max-items 100 --pause-sec 30
```

If Wikimedia Commons rate-limits the download step, the script continues with
whatever was already downloaded and still refreshes clips, keyframes, manifests,
validation, and review reports.

## Local Baseline Preview

Before running a real neural model, generate a cheap local preview from
keyframes:

```powershell
python scripts\generate_baseline_video.py outputs\commons_009_Dominance_hierarchy_in_a_herd_of_horses\generation_plan.json --force
```

This creates a non-ML `final_baseline.mp4` that proves the timeline, segment,
and stitching pipeline works.
