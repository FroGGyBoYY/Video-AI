"""Create concise horse-focused captions for VideoTuna CSV exports."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/exports/horse_segments/videotuna")
    parser.add_argument("--output-dir", default="data/exports/horse_segments_refined/videotuna")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = ROOT / args.input_dir
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val"):
        input_path = input_dir / f"{split}.csv"
        output_path = output_dir / f"{split}.csv"
        if not input_path.exists():
            print(f"missing: {input_path}")
            continue
        rows = refine_csv(input_path, output_path)
        print(f"{split}: {rows} rows -> {output_path}")
    return 0


def refine_csv(input_path: Path, output_path: Path) -> int:
    with input_path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    for row in rows:
        caption = caption_for_path(row.get("path", ""))
        if "caption" in row:
            row["caption"] = caption
        if "text" in row:
            row["text"] = caption

    with output_path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def caption_for_path(path: str) -> str:
    value = path.lower()
    base = "realistic video of a horse with natural four-legged anatomy"

    if "dominance_hierarchy" in value or "herd_of_horses" in value:
        return f"{base}, a herd of horses moving together in an open field, stable bodies, natural motion"
    if "cross_country" in value or "nationale_military" in value:
        return f"{base}, a horse and rider moving through a cross country course and jumping obstacles"
    if "nyquist" in value or "justify" in value or "starting_gate" in value:
        return f"{base}, a racehorse with a jockey near the starting gate before a race"
    if "pre_race" in value or "horse_parade" in value:
        return f"{base}, racehorses walking in a pre-race parade with riders, side view"
    if "harddraverijen" in value or "paardenrennen" in value or "californ" in value:
        return f"{base}, horses racing on a track, side view, smooth running gait"
    if "bits_and_pieces" in value or "coach_and_horses" in value:
        return f"{base}, horses pulling a carriage through a town street, steady forward movement"
    if "voorjaar" in value or "boerderij" in value:
        return f"{base}, a horse and foal in a farm field with calm natural movement"
    return f"{base}, horse moving naturally in an outdoor scene, stable camera, realistic motion"


if __name__ == "__main__":
    raise SystemExit(main())
