"""Check whether the current machine is suitable for video LoRA training."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect local training environment.")
    parser.add_argument("--train-manifest", default="data/manifests/train_multikeyframe.jsonl")
    parser.add_argument("--val-manifest", default="data/manifests/val_multikeyframe.jsonl")
    parser.add_argument("--report", default="outputs/training_environment_report.md")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train_path = (ROOT / args.train_manifest).resolve()
    val_path = (ROOT / args.val_manifest).resolve()
    report_path = (ROOT / args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": platform.os.cpu_count(),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "nvidia_smi": nvidia_info(),
        "torch": torch_info(),
        "disk": disk_info(ROOT),
        "manifests": {
            "train": manifest_info(train_path),
            "val": manifest_info(val_path),
        },
    }
    report_path.write_text(render_report(info), encoding="utf-8")
    print(f"report: {report_path}")
    print(f"cuda_available: {info['torch'].get('cuda_available')}")
    print(f"nvidia_gpu: {bool(info['nvidia_smi'].get('gpus'))}")
    return 0


def nvidia_info() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False, "gpus": [], "reason": "nvidia-smi not found"}
    query = "--query-gpu=name,memory.total,driver_version"
    command = [exe, query, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return {"available": False, "gpus": [], "reason": result.stderr.strip()}
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "memory_mb": int(float(parts[1])), "driver": parts[2]})
    return {"available": True, "gpus": gpus}


def torch_info() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"installed": False, "cuda_available": False}
    import torch  # type: ignore

    info: dict[str, Any] = {
        "installed": True,
        "version": getattr(torch, "__version__", "unknown"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        info["devices"] = [
            {
                "name": torch.cuda.get_device_name(index),
                "memory_gb": round(torch.cuda.get_device_properties(index).total_memory / 1024**3, 2),
            }
            for index in range(torch.cuda.device_count())
        ]
    return info


def disk_info(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    return {
        "total_gb": round(usage.total / 1024**3, 2),
        "free_gb": round(usage.free / 1024**3, 2),
        "used_gb": round(usage.used / 1024**3, 2),
    }


def manifest_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "items": 0, "path": str(path)}
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    missing = 0
    for item in items:
        clip = ROOT / str(item.get("clip_path", ""))
        if not clip.exists():
            missing += 1
        for keyframe in item.get("keyframes") or []:
            image = ROOT / str(keyframe.get("image_path", ""))
            if not image.exists():
                missing += 1
    return {"exists": True, "items": len(items), "missing_files": missing, "path": str(path)}


def render_report(info: dict[str, Any]) -> str:
    nvidia = info["nvidia_smi"]
    torch = info["torch"]
    disk = info["disk"]
    lines = [
        "# Training Environment Report",
        "",
        "## Machine",
        f"- Platform: {info['platform']}",
        f"- Python: {info['python']}",
        f"- CPU cores: {info['cpu_count']}",
        f"- Disk free: {disk['free_gb']} GB",
        f"- ffmpeg: {'yes' if info['ffmpeg'] else 'no'}",
        f"- ffprobe: {'yes' if info['ffprobe'] else 'no'}",
        "",
        "## GPU",
    ]
    if nvidia.get("gpus"):
        for gpu in nvidia["gpus"]:
            lines.append(f"- {gpu['name']}: {gpu['memory_mb']} MB VRAM, driver {gpu['driver']}")
    else:
        lines.append(f"- No NVIDIA GPU detected: {nvidia.get('reason')}")
    lines.extend(
        [
            "",
            "## Torch",
            f"- Installed: {torch.get('installed')}",
            f"- CUDA available: {torch.get('cuda_available')}",
            "",
            "## Manifests",
        ]
    )
    for name, manifest in info["manifests"].items():
        lines.append(
            f"- {name}: exists={manifest['exists']} items={manifest['items']} "
            f"missing_files={manifest.get('missing_files', 0)}"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "- Local machine is good for data preparation and dry-runs.",
            "- Real video LoRA training should run on a CUDA GPU machine.",
            "- Target a GPU with at least 24 GB VRAM for first experiments.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
