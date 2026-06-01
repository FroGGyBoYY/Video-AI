"""Dry-run Wan commands from a generation plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.adapters.wan_adapter import WanAdapter, WanAdapterConfig
from src.timeline.schema import SegmentPlan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or run Wan commands from generation_plan.json.")
    parser.add_argument("plan", help="Path to generation_plan.json")
    parser.add_argument("--output-dir", default=None, help="Directory for segment mp4 files")
    parser.add_argument("--run", action="store_true", help="Actually execute Wan instead of dry-run")
    parser.add_argument("--ckpt-dir", default="checkpoints/Wan2.2-TI2V-5B")
    parser.add_argument("--repo-path", default="external_repos/Wan2.2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    plan_path = Path(args.plan)
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir) if args.output_dir else plan_path.parent / "segments"
    adapter = WanAdapter(WanAdapterConfig(repo_path=args.repo_path, checkpoint_dir=args.ckpt_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    for raw in data.get("segments", []):
        segment = SegmentPlan(
            id=raw["id"],
            index=raw["index"],
            start_sec=raw["start_sec"],
            end_sec=raw["end_sec"],
            start_keyframe_id=raw.get("start_keyframe_id"),
            end_keyframe_id=raw.get("end_keyframe_id"),
            prompt=raw.get("prompt", ""),
            negative_prompt=raw.get("negative_prompt", ""),
            width=raw.get("width", data["project"]["width"]),
            height=raw.get("height", data["project"]["height"]),
            fps=raw.get("fps", data["project"]["fps"]),
            seed=raw.get("seed"),
            conditioning=raw.get("conditioning", {}),
            warnings=raw.get("warnings", []),
        )
        output_path = output_dir / f"{segment.id}.mp4"
        command = adapter.build_command(segment, output_path)
        print(WanAdapter.command_to_string(command))
        if args.run:
            adapter.generate_segment(segment, output_dir, dry_run=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
