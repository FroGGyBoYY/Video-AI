"""Summarize training metrics, checkpoints, and validation samples.

This script is intentionally lightweight: it does not import ML frameworks. On a
GPU machine, point it at an experiment folder containing a JSONL/CSV metrics log
and it will produce a markdown progress report plus a small SVG loss chart.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


LOSS_KEYS = ("loss", "train_loss", "denoise_loss", "mse_loss")
VAL_LOSS_KEYS = ("val_loss", "validation_loss")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a compact training progress report.")
    parser.add_argument("--experiment-dir", default="experiments/lora_test")
    parser.add_argument("--metrics", default=None, help="Metrics JSONL/CSV path. Defaults to experiment training_metrics.jsonl.")
    parser.add_argument("--output", default="outputs/training_progress_report.md")
    parser.add_argument("--chart", default="outputs/training_loss_curve.svg")
    parser.add_argument("--summary-json", default="outputs/training_progress_summary.json")
    parser.add_argument("--max-samples", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    experiment_dir = (ROOT / args.experiment_dir).resolve()
    metrics_path = (ROOT / args.metrics).resolve() if args.metrics else experiment_dir / "training_metrics.jsonl"
    output_path = (ROOT / args.output).resolve()
    chart_path = (ROOT / args.chart).resolve()
    summary_path = (ROOT / args.summary_json).resolve()
    for path in (output_path.parent, chart_path.parent, summary_path.parent):
        path.mkdir(parents=True, exist_ok=True)

    metrics = load_metrics(metrics_path)
    checkpoints = find_checkpoints(experiment_dir)
    samples = find_samples(experiment_dir, args.max_samples)
    summary = summarize(metrics, checkpoints, samples, experiment_dir, metrics_path, chart_path)

    chart_path.write_text(render_svg_chart(metrics), encoding="utf-8")
    output_path.write_text(render_report(summary, metrics, checkpoints, samples, chart_path), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"report: {output_path}")
    print(f"chart: {chart_path}")
    print(f"summary_json: {summary_path}")
    print(f"metrics: {len(metrics)}")
    print(f"checkpoints: {len(checkpoints)}")
    print(f"samples: {len(samples)}")
    return 0


def load_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
        return normalize_rows(rows)
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return normalize_rows(rows)


def normalize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["step"] = int(float(item.get("step", len(normalized))))
        for key in ("epoch", "lr", "gpu_vram_gb", "seconds_per_step", *LOSS_KEYS, *VAL_LOSS_KEYS):
            if key in item and item[key] not in ("", None):
                item[key] = maybe_float(item[key])
        normalized.append(item)
    return sorted(normalized, key=lambda value: int(value.get("step", 0)))


def maybe_float(value: Any) -> float | Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return number if math.isfinite(number) else value


def find_checkpoints(experiment_dir: Path) -> list[dict[str, Any]]:
    patterns = ("*.safetensors", "*.pt", "*.pth", "*.bin", "checkpoint-*", "step_*")
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(path for path in experiment_dir.rglob(pattern) if path.exists())
    unique = sorted(set(paths), key=lambda path: path.stat().st_mtime)
    return [
        {
            "path": rel(path),
            "name": path.name,
            "size_mb": round(path.stat().st_size / 1024 / 1024, 3) if path.is_file() else 0.0,
            "kind": "file" if path.is_file() else "directory",
        }
        for path in unique
    ]


def find_samples(experiment_dir: Path, limit: int) -> list[dict[str, Any]]:
    suffixes = {".mp4", ".webm", ".mov", ".gif", ".png", ".jpg", ".jpeg"}
    sample_roots = [
        experiment_dir / "samples",
        experiment_dir / "validation_samples",
        experiment_dir / "eval",
        experiment_dir / "previews",
    ]
    paths: list[Path] = []
    for root in sample_roots:
        if root.exists():
            paths.extend(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)
    unique = sorted(set(paths), key=lambda path: path.stat().st_mtime, reverse=True)[:limit]
    return [
        {
            "path": rel(path),
            "name": path.name,
            "size_mb": round(path.stat().st_size / 1024 / 1024, 3),
        }
        for path in unique
    ]


def summarize(
    metrics: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    experiment_dir: Path,
    metrics_path: Path,
    chart_path: Path,
) -> dict[str, Any]:
    train_points = [(item["step"], loss_value(item, LOSS_KEYS)) for item in metrics]
    train_points = [(step, loss) for step, loss in train_points if loss is not None]
    val_points = [(item["step"], loss_value(item, VAL_LOSS_KEYS)) for item in metrics]
    val_points = [(step, loss) for step, loss in val_points if loss is not None]

    warnings: list[str] = []
    status = "no_metrics" if not metrics else "observed"
    if not metrics:
        warnings.append("No metrics log found yet.")
    if train_points:
        first_loss = train_points[0][1]
        last_loss = train_points[-1][1]
        if last_loss > first_loss:
            warnings.append("Latest train loss is higher than the first logged train loss.")
    else:
        first_loss = None
        last_loss = None
        if metrics:
            warnings.append("Metrics exist, but no train loss field was recognized.")
    if not checkpoints:
        warnings.append("No checkpoint files found yet.")
    if not samples:
        warnings.append("No validation sample files found yet.")

    return {
        "status": status,
        "experiment_dir": rel(experiment_dir),
        "metrics_path": rel(metrics_path),
        "chart_path": rel(chart_path),
        "metric_rows": len(metrics),
        "first_step": metrics[0].get("step") if metrics else None,
        "latest_step": metrics[-1].get("step") if metrics else None,
        "first_train_loss": round(first_loss, 6) if isinstance(first_loss, float) else None,
        "latest_train_loss": round(last_loss, 6) if isinstance(last_loss, float) else None,
        "best_train_loss": round(min((loss for _, loss in train_points), default=0.0), 6) if train_points else None,
        "latest_val_loss": round(val_points[-1][1], 6) if val_points else None,
        "checkpoints": len(checkpoints),
        "samples": len(samples),
        "warnings": warnings,
    }


def loss_value(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def render_svg_chart(metrics: list[dict[str, Any]]) -> str:
    train = [(item["step"], loss_value(item, LOSS_KEYS)) for item in metrics]
    train = [(step, loss) for step, loss in train if loss is not None]
    val = [(item["step"], loss_value(item, VAL_LOSS_KEYS)) for item in metrics]
    val = [(step, loss) for step, loss in val if loss is not None]
    width, height = 900, 360
    margin = 48
    if not train and not val:
        return empty_svg(width, height, "No training metrics yet")

    points = train + val
    min_step = min(step for step, _ in points)
    max_step = max(step for step, _ in points)
    min_loss = min(loss for _, loss in points)
    max_loss = max(loss for _, loss in points)
    if min_loss == max_loss:
        min_loss *= 0.95
        max_loss *= 1.05
    if min_step == max_step:
        max_step += 1

    def project(step: int, loss: float) -> tuple[float, float]:
        x = margin + (step - min_step) / (max_step - min_step) * (width - margin * 2)
        y = height - margin - (loss - min_loss) / (max_loss - min_loss) * (height - margin * 2)
        return x, y

    train_path = svg_polyline(train, project)
    val_points = "".join(svg_circle(*project(step, loss), "#f97316") for step, loss in val)
    grid = "\n".join(
        f'<line x1="{margin}" y1="{y}" x2="{width - margin}" y2="{y}" stroke="#e5e7eb" stroke-width="1" />'
        for y in (margin, height / 2, height - margin)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="{margin}" y="28" font-family="Arial, sans-serif" font-size="18" fill="#111827">Training Loss</text>
  {grid}
  <line x1="{margin}" y1="{height - margin}" x2="{width - margin}" y2="{height - margin}" stroke="#9ca3af" />
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" stroke="#9ca3af" />
  <text x="{margin}" y="{height - 12}" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">step {min_step}</text>
  <text x="{width - margin - 70}" y="{height - 12}" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">step {max_step}</text>
  <text x="8" y="{margin + 4}" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{max_loss:.4f}</text>
  <text x="8" y="{height - margin + 4}" font-family="Arial, sans-serif" font-size="12" fill="#4b5563">{min_loss:.4f}</text>
  {train_path}
  {val_points}
  <rect x="{width - 210}" y="20" width="150" height="48" fill="#ffffff" stroke="#e5e7eb" />
  <line x1="{width - 195}" y1="38" x2="{width - 165}" y2="38" stroke="#2563eb" stroke-width="3" />
  <text x="{width - 155}" y="42" font-family="Arial, sans-serif" font-size="12" fill="#111827">train loss</text>
  <circle cx="{width - 180}" cy="58" r="4" fill="#f97316" />
  <text x="{width - 155}" y="62" font-family="Arial, sans-serif" font-size="12" fill="#111827">val loss</text>
</svg>
"""


def svg_polyline(points: list[tuple[int, float]], project: Any) -> str:
    if len(points) < 2:
        return ""
    value = " ".join(f"{x:.2f},{y:.2f}" for x, y in (project(step, loss) for step, loss in points))
    return f'<polyline points="{value}" fill="none" stroke="#2563eb" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />'


def svg_circle(x: float, y: float, color: str) -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}" />'


def empty_svg(width: int, height: int, message: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff" />
  <text x="40" y="60" font-family="Arial, sans-serif" font-size="20" fill="#111827">{message}</text>
</svg>
"""


def render_report(
    summary: dict[str, Any],
    metrics: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    chart_path: Path,
) -> str:
    chart_rel = rel(chart_path)
    lines = [
        "# Training Progress Report",
        "",
        "## Summary",
        f"- Status: {summary['status']}",
        f"- Experiment dir: `{summary['experiment_dir']}`",
        f"- Metrics: `{summary['metrics_path']}`",
        f"- Metric rows: {summary['metric_rows']}",
        f"- Latest step: {summary['latest_step']}",
        f"- First train loss: {summary['first_train_loss']}",
        f"- Latest train loss: {summary['latest_train_loss']}",
        f"- Best train loss: {summary['best_train_loss']}",
        f"- Latest val loss: {summary['latest_val_loss']}",
        f"- Checkpoints found: {summary['checkpoints']}",
        f"- Samples found: {summary['samples']}",
        "",
        "## Loss Chart",
        f"![Training loss]({chart_rel})",
        "",
        "## Latest Metrics",
    ]
    for item in metrics[-8:]:
        loss = loss_value(item, LOSS_KEYS)
        val_loss = loss_value(item, VAL_LOSS_KEYS)
        extras = []
        if loss is not None:
            extras.append(f"loss={loss:.6f}")
        if val_loss is not None:
            extras.append(f"val_loss={val_loss:.6f}")
        if item.get("lr") is not None:
            extras.append(f"lr={item['lr']}")
        if item.get("gpu_vram_gb") is not None:
            extras.append(f"vram={item['gpu_vram_gb']}GB")
        lines.append(f"- step `{item.get('step')}`: " + (", ".join(extras) if extras else "logged"))
    if not metrics:
        lines.append("- No metrics yet.")

    lines.extend(["", "## Checkpoints"])
    if checkpoints:
        for item in checkpoints[-10:]:
            lines.append(f"- `{item['path']}` ({item['kind']}, {item['size_mb']} MB)")
    else:
        lines.append("- None yet.")

    lines.extend(["", "## Validation Samples"])
    if samples:
        for item in samples:
            lines.append(f"- `{item['path']}` ({item['size_mb']} MB)")
    else:
        lines.append("- None yet.")

    if summary["warnings"]:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in summary["warnings"])
    lines.extend(
        [
            "",
            "## How To Read This",
            "- Loss should generally go down, but it does not guarantee beautiful video.",
            "- Checkpoints are saved LoRA/model states.",
            "- Validation samples are the real visual proof; compare them across steps.",
        ]
    )
    return "\n".join(lines) + "\n"


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
