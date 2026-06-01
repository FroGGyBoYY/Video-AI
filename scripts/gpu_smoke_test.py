"""Run fast GPU-machine checks before spending time on real training."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fast smoke test for a GPU training machine.")
    parser.add_argument("--videotuna-csv", default="data/exports/videotuna/train.csv")
    parser.add_argument("--opensora-csv", default="data/exports/opensora/train.csv")
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--report", default="outputs/gpu_smoke_test_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report_path = (ROOT / args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    checks.append(check_python())
    checks.append(check_torch())
    checks.append(check_tool("ffmpeg"))
    checks.append(check_tool("ffprobe"))
    checks.extend(check_csv(ROOT / args.videotuna_csv, args.max_samples, "VideoTuna"))
    checks.extend(check_csv(ROOT / args.opensora_csv, args.max_samples, "Open-Sora"))

    errors = [check for check in checks if check["status"] == "error"]
    warnings = [check for check in checks if check["status"] == "warning"]
    report_path.write_text(render_report(checks, errors, warnings), encoding="utf-8")
    print(f"report: {report_path}")
    print(f"errors: {len(errors)} warnings: {len(warnings)}")
    return 1 if errors else 0


def check_python() -> dict[str, Any]:
    return {"name": "python", "status": "ok", "detail": sys.version.split()[0]}


def check_torch() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"name": "torch", "status": "warning", "detail": "torch is not installed"}
    import torch  # type: ignore

    if not torch.cuda.is_available():
        return {"name": "cuda", "status": "error", "detail": f"torch {torch.__version__}, CUDA not available"}
    devices = [
        f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB)"
        for i in range(torch.cuda.device_count())
    ]
    return {"name": "cuda", "status": "ok", "detail": "; ".join(devices)}


def check_tool(name: str) -> dict[str, Any]:
    path = shutil.which(name)
    return {
        "name": name,
        "status": "ok" if path else "error",
        "detail": path or f"{name} not found",
    }


def check_csv(path: Path, max_samples: int, label: str) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if not path.exists():
        return [{"name": f"{label} csv", "status": "error", "detail": f"missing {path}"}]
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    checks.append({"name": f"{label} rows", "status": "ok" if rows else "error", "detail": str(len(rows))})
    for index, row in enumerate(rows[:max_samples], start=1):
        video = ROOT / row["path"]
        if not video.exists():
            checks.append({"name": f"{label} video {index}", "status": "error", "detail": f"missing {video}"})
            continue
        checks.append(probe_video(video, f"{label} video {index}"))
        for key in ("keyframe_start", "keyframe_middle", "keyframe_end"):
            if key in row and row[key]:
                image = ROOT / row[key]
                checks.append(
                    {
                        "name": f"{label} {key} {index}",
                        "status": "ok" if image.exists() else "error",
                        "detail": row[key],
                    }
                )
        if "ref" in row and row["ref"]:
            for ref_index, ref in enumerate(row["ref"].split(";"), start=1):
                image = ROOT / ref
                checks.append(
                    {
                        "name": f"{label} ref {index}.{ref_index}",
                        "status": "ok" if image.exists() else "error",
                        "detail": ref,
                    }
                )
    return checks


def probe_video(path: Path, name: str) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        ffmpeg_arg(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, check=False)
    if result.returncode != 0:
        return {"name": name, "status": "error", "detail": result.stderr.strip()}
    data = json.loads(result.stdout)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    detail = (
        f"{stream.get('width')}x{stream.get('height')}, "
        f"fps={stream.get('avg_frame_rate')}, duration={fmt.get('duration')}"
    )
    return {"name": name, "status": "ok", "detail": detail}


def render_report(checks: list[dict[str, Any]], errors: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> str:
    lines = [
        "# GPU Smoke Test Report",
        "",
        f"- Checks: {len(checks)}",
        f"- Errors: {len(errors)}",
        f"- Warnings: {len(warnings)}",
        "",
        "## Results",
    ]
    for check in checks:
        lines.append(f"- {check['status'].upper()} `{check['name']}`: {check['detail']}")
    return "\n".join(lines) + "\n"


def ffmpeg_arg(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
