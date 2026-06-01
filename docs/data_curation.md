# Training Data Curation

The first model improvement should be data quality, not bigger training.
Wikimedia captions are legal and useful, but many are long archival
descriptions. A video LoRA smoke test needs compact visual prompts.

## Pipeline

```text
raw Commons metadata
-> prepared clip + keyframes
-> train_multikeyframe / val_multikeyframe
-> curated train/val manifests
-> VideoTuna/Open-Sora CSV exports
-> GPU smoke training
```

## Commands

```powershell
python scripts\curate_training_manifest.py
python scripts\export_training_formats.py --train data\manifests\train_curated.jsonl --val data\manifests\val_curated.jsonl
python scripts\train_lora_dry_run.py --write-plan
```

## Files

- `configs/data/caption_overrides.json`: manual prompt fixes for small datasets.
- `data/manifests/train_curated.jsonl`: train split with short prompts.
- `data/manifests/val_curated.jsonl`: validation split with short prompts.
- `outputs/data_curation_report.md`: before/after caption report.
- `data/exports/videotuna/*.csv`: external repo CSV with curated captions.
- `data/exports/opensora/*.csv`: external repo CSV with curated captions.

## Rule

Keep original captions and attribution metadata, but train on short prompts.
This lets us stay legal and traceable while giving the model cleaner text.
