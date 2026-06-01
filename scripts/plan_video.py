"""Create a generation plan from a multi-keyframe timeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.inference.pipeline import TimelinePlanningPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plan a multi-keyframe video generation job.")
    parser.add_argument("timeline", help="Path to timeline YAML/JSON")
    parser.add_argument("--output-root", default="outputs", help="Directory for generated plans")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pipeline = TimelinePlanningPipeline(project_root=ROOT)
    timeline = pipeline.parse_timeline(args.timeline)
    plan = pipeline.split_into_segments(timeline)
    output_dir = Path(args.output_root) / timeline.project.name
    plan_path, report_path = pipeline.write_plan(plan, output_dir)
    print(f"generation_plan: {plan_path}")
    print(f"report: {report_path}")
    if plan.errors:
        print("status: errors")
        return 1
    print("status: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
