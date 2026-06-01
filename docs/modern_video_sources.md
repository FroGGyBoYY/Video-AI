# Modern Video Sources

We keep Wikimedia Commons as a traceable legal base, but newer footage can come
from stock-video APIs or local files that we have permission to use.

## Recommended Budget Path

1. Start with Wikimedia Commons for legal/test coverage.
2. Add Pexels or Pixabay only in small batches with API keys.
3. Import any local videos we have rights to use.
4. Merge prepared manifests.
5. Curate captions before training.

## Pexels

Pexels provides free stock photos and videos under the Pexels License. Use the
official API and read the current license before training or publishing outputs.

```powershell
$env:PEXELS_API_KEY="your_key_here"
python scripts\download_stock_video_sample.py --source pexels --max-videos 12 --max-total-mb 500 --max-video-mb 80
python scripts\prepare_video_tests.py --manifest data\manifests\pexels_raw.jsonl --output-manifest data\manifests\pexels_video_tests.jsonl --clip-dir data\clips\pexels_test --keyframe-dir data\keyframes\pexels_test --timeline-dir configs\inference\pexels_tests --max-items 50
```

## Pixabay

Pixabay provides video search through its official API. Use the current Pixabay
Content License and keep metadata in the manifest.

```powershell
$env:PIXABAY_API_KEY="your_key_here"
python scripts\download_stock_video_sample.py --source pixabay --max-videos 12 --max-total-mb 500 --max-video-mb 80
python scripts\prepare_video_tests.py --manifest data\manifests\pixabay_raw.jsonl --output-manifest data\manifests\pixabay_video_tests.jsonl --clip-dir data\clips\pixabay_test --keyframe-dir data\keyframes\pixabay_test --timeline-dir configs\inference\pixabay_tests --max-items 50
```

## Local Files

Put files into `data/local_videos` and import them:

```powershell
python scripts\import_local_videos.py --caption-mode filename --license "custom/local permission"
python scripts\prepare_video_tests.py --manifest data\manifests\local_raw.jsonl --output-manifest data\manifests\local_video_tests.jsonl --clip-dir data\clips\local_test --keyframe-dir data\keyframes\local_test --timeline-dir configs\inference\local_tests --max-items 50
```

## Merge Everything

```powershell
python scripts\merge_prepared_manifests.py
python scripts\build_training_manifest.py --input data\manifests\video_tests_merged.jsonl --val-every 5
python scripts\curate_training_manifest.py
python scripts\export_training_formats.py --train data\manifests\train_curated.jsonl --val data\manifests\val_curated.jsonl
python scripts\train_lora_dry_run.py --write-plan
```

## Rule

Do not bulk-download first. Add 10-20 videos, validate, review captions, then
grow again.
