"""Build train/validation manifests from prepared video test samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a training JSONL manifest from prepared video tests.")
    parser.add_argument("--input", default="data/manifests/video_tests.jsonl", help="Prepared video tests manifest.")
    parser.add_argument("--train-output", default="data/manifests/train_multikeyframe.jsonl")
    parser.add_argument("--val-output", default="data/manifests/val_multikeyframe.jsonl")
    parser.add_argument("--report", default="outputs/dataset_training_report.md")
    parser.add_argument("--val-every", type=int, default=5, help="Every Nth item goes to validation.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = (ROOT / args.input).resolve()
    train_path = (ROOT / args.train_output).resolve()
    val_path = (ROOT / args.val_output).resolve()
    report_path = (ROOT / args.report).resolve()
    for path in (train_path.parent, val_path.parent, report_path.parent):
        path.mkdir(parents=True, exist_ok=True)

    prepared = load_jsonl(input_path)
    examples = [build_example(item, index) for index, item in enumerate(prepared, start=1)]
    examples = [item for item in examples if item is not None]
    train, val = split_examples(examples, args.val_every)

    write_jsonl(train_path, train)
    write_jsonl(val_path, val)
    report_path.write_text(render_report(examples, train, val, train_path, val_path), encoding="utf-8")

    print(f"train_manifest: {train_path}")
    print(f"val_manifest: {val_path}")
    print(f"report: {report_path}")
    print(f"examples: {len(examples)} train={len(train)} val={len(val)}")
    return 0 if examples else 1


def build_example(item: dict[str, Any], index: int) -> dict[str, Any] | None:
    source = item.get("source") or {}
    clip_path = str(item.get("clip_path") or "")
    if not clip_path or not (ROOT / clip_path).exists():
        return None

    keyframes = []
    for frame_index, frame in enumerate(item.get("keyframes") or [], start=1):
        image_path = str(frame.get("image_path") or "")
        if not image_path or not (ROOT / image_path).exists():
            continue
        keyframes.append(
            {
                "id": f"kf_{frame_index:03d}",
                "role": frame.get("label", "keyframe"),
                "time_sec": frame.get("time_sec", 0.0),
                "image_path": image_path,
                "strength": 0.85,
                "lock_subject": True,
            }
        )
    if len(keyframes) < 2:
        return None

    caption = str(source.get("caption") or source.get("title") or item.get("id") or "")
    return {
        "id": f"train_{index:05d}",
        "task": "multi_keyframe_text_to_video",
        "clip_path": clip_path,
        "caption": caption,
        "negative_prompt": "flickering, broken anatomy, unstable background, low quality, watermark",
        "duration_sec": item.get("duration_sec"),
        "fps": item.get("fps"),
        "width": item.get("width"),
        "height": item.get("height"),
        "keyframes": keyframes,
        "conditioning": {
            "text": caption,
            "keyframe_roles": [frame["role"] for frame in keyframes],
            "timeline_times_sec": [frame["time_sec"] for frame in keyframes],
        },
        "source": {
            "dataset": "Wikimedia Commons",
            "page_url": source.get("page_url", ""),
            "source_url": source.get("source_url", ""),
            "license": source.get("license_short_name") or source.get("license") or "",
            "license_url": source.get("license_url", ""),
            "artist": source.get("artist", ""),
            "attribution": source.get("attribution") or source.get("credit") or "",
        },
    }


def split_examples(examples: list[dict[str, Any]], val_every: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(examples) == 1:
        return examples, []
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for index, item in enumerate(examples, start=1):
        if val_every > 0 and index % val_every == 0:
            val.append(item)
        else:
            train.append(item)
    if not val and train:
        val.append(train.pop())
    return train, val


def render_report(
    examples: list[dict[str, Any]],
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    train_path: Path,
    val_path: Path,
) -> str:
    licenses = sorted({item["source"]["license"] for item in examples if item["source"]["license"]})
    total_duration = sum(float(item.get("duration_sec") or 0.0) for item in examples)
    lines = [
        "# Dataset Training Report",
        "",
        "## Summary",
        f"- Examples: {len(examples)}",
        f"- Train examples: {len(train)}",
        f"- Validation examples: {len(val)}",
        f"- Total prepared duration: {total_duration:.2f}s",
        f"- Train manifest: {train_path.relative_to(ROOT).as_posix()}",
        f"- Validation manifest: {val_path.relative_to(ROOT).as_posix()}",
        "",
        "## Licenses",
    ]
    lines.extend(f"- {license_name}" for license_name in licenses)
    lines.extend(
        [
            "",
            "## Training Status",
            "- Ready for dataset-loader tests.",
            "- Ready for cloud/GPU LoRA experiments.",
            "- Not enough for a useful model yet; this is a smoke-test dataset.",
        ]
    )
    return "\n".join(lines) + "\n"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
