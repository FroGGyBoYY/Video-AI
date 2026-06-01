"""Download a small legal stock-video sample from Pexels or Pixabay.

Both providers require API keys. The script is conservative by design: it uses
per-file and total-size limits, keeps license metadata, and writes a raw JSONL
manifest compatible with `prepare_video_tests.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "video-ai-architecture-lab/0.1 (stock video dataset preparation)"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


DEFAULT_QUERIES = [
    "horse running cinematic",
    "city street cinematic",
    "forest walking",
    "ocean waves",
    "mountain landscape",
    "person walking camera movement",
    "drone nature landscape",
    "waterfall slow motion",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a small Pexels/Pixabay video sample.")
    parser.add_argument("--source", choices=["pexels", "pixabay"], required=True)
    parser.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES)
    parser.add_argument("--api-key", default=None, help="API key. If omitted, reads provider env var.")
    parser.add_argument("--max-videos", type=int, default=12)
    parser.add_argument("--max-total-mb", type=float, default=500.0)
    parser.add_argument("--max-video-mb", type=float, default=80.0)
    parser.add_argument("--min-duration-sec", type=float, default=3.0)
    parser.add_argument("--max-duration-sec", type=float, default=20.0)
    parser.add_argument("--min-free-gb", type=float, default=100.0)
    parser.add_argument("--search-limit", type=int, default=20)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pause-sec", type=float, default=4.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    api_key = args.api_key or os.environ.get(env_var(args.source))
    if not api_key:
        print(f"Missing API key. Set {env_var(args.source)} or pass --api-key.", file=sys.stderr)
        return 2

    output_dir = (ROOT / (args.output_dir or f"data/raw_videos/{args.source}_test")).resolve()
    manifest_path = (ROOT / (args.manifest or f"data/manifests/{args.source}_raw.jsonl")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_manifest(manifest_path)
    existing_urls = {item.get("source_url") for item in existing}
    existing_ids = {item.get("id") for item in existing}

    selected: list[dict[str, Any]] = []
    for query in args.queries:
        candidates = search_provider(args.source, query, api_key, args.search_limit)
        for candidate in candidates:
            if len(selected) >= args.max_videos:
                break
            if candidate["id"] in existing_ids or candidate["source_url"] in existing_urls:
                continue
            if candidate["id"] in {item["id"] for item in selected}:
                continue
            duration = float(candidate.get("duration_sec") or 0.0)
            if duration < args.min_duration_sec or duration > args.max_duration_sec:
                continue
            selected.append(candidate)
        if len(selected) >= args.max_videos:
            break

    if not selected:
        print("No matching videos found under the current limits.")
        return 1

    print(f"Selected {len(selected)} candidates:")
    for item in selected:
        print(f"- {item['title']} | {item.get('duration_sec', 0)}s | {item['license_short_name']}")
    if args.dry_run:
        print("Dry run complete; no files downloaded.")
        return 0

    max_total_bytes = int(args.max_total_mb * 1024 * 1024)
    max_video_bytes = int(args.max_video_mb * 1024 * 1024)
    total_downloaded = 0
    downloaded = 0
    for item in selected:
        ensure_free_space(output_dir, args.min_free_gb)
        local_path = output_dir / f"{slugify(item['id'] + '_' + item['title'])}.mp4"
        if local_path.exists() and local_path.stat().st_size > 0:
            size = local_path.stat().st_size
            print(f"Already present: {local_path.name}")
        else:
            print(f"Downloading: {local_path.name}")
            size = download_with_limits(item["source_url"], local_path, max_video_bytes)
        if total_downloaded + size > max_total_bytes:
            if local_path.exists():
                local_path.unlink()
            print("Reached total download budget; stopping.")
            break
        total_downloaded += size
        item["local_path"] = rel(local_path)
        item["size_bytes"] = size
        item["size_mb"] = round(size / 1024 / 1024, 2)
        append_jsonl(manifest_path, item)
        downloaded += 1
        time.sleep(args.pause_sec)

    print(f"Manifest: {manifest_path}")
    print(f"Downloaded this run: {downloaded} videos, {total_downloaded / 1024 / 1024:.1f} MB")
    return 0 if downloaded else 1


def env_var(source: str) -> str:
    return "PEXELS_API_KEY" if source == "pexels" else "PIXABAY_API_KEY"


def search_provider(source: str, query: str, api_key: str, limit: int) -> list[dict[str, Any]]:
    if source == "pexels":
        return search_pexels(query, api_key, limit)
    return search_pixabay(query, api_key, limit)


def search_pexels(query: str, api_key: str, limit: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"query": query, "per_page": str(min(limit, 80)), "orientation": "landscape"})
    request = urllib.request.Request(
        f"https://api.pexels.com/videos/search?{params}",
        headers={"Authorization": api_key, "User-Agent": USER_AGENT},
    )
    data = read_json_request(request)
    results: list[dict[str, Any]] = []
    for video in data.get("videos", []):
        file_info = choose_pexels_file(video.get("video_files") or [])
        if not file_info:
            continue
        author = (video.get("user") or {}).get("name", "")
        title = title_from_url(video.get("url", "")) or f"pexels video {video.get('id')}"
        results.append(
            {
                "id": f"pexels_{video.get('id')}",
                "title": title,
                "caption": title,
                "source_url": file_info["link"],
                "page_url": video.get("url", ""),
                "mime": file_info.get("file_type", "video/mp4"),
                "media_type": "VIDEO",
                "width": file_info.get("width") or video.get("width"),
                "height": file_info.get("height") or video.get("height"),
                "duration_sec": video.get("duration"),
                "license": "Pexels License",
                "license_short_name": "Pexels",
                "license_url": "https://www.pexels.com/license/",
                "artist": author,
                "attribution": author,
                "downloaded_from": "Pexels API",
                "query": query,
            }
        )
    return results


def choose_pexels_file(files: list[dict[str, Any]]) -> dict[str, Any] | None:
    mp4s = [item for item in files if str(item.get("file_type", "")).lower() == "video/mp4"]
    if not mp4s:
        return None
    usable = [item for item in mp4s if int(item.get("height") or 0) <= 720]
    candidates = usable or mp4s
    return sorted(candidates, key=lambda item: abs(int(item.get("height") or 720) - 720))[0]


def search_pixabay(query: str, api_key: str, limit: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "key": api_key,
            "q": query,
            "per_page": str(min(max(limit, 3), 200)),
            "video_type": "film",
            "safesearch": "true",
        }
    )
    request = urllib.request.Request(f"https://pixabay.com/api/videos/?{params}", headers={"User-Agent": USER_AGENT})
    data = read_json_request(request)
    results: list[dict[str, Any]] = []
    for video in data.get("hits", []):
        file_info = choose_pixabay_file(video.get("videos") or {})
        if not file_info:
            continue
        title = normalize_title(video.get("tags") or f"pixabay video {video.get('id')}")
        author = video.get("user", "")
        results.append(
            {
                "id": f"pixabay_{video.get('id')}",
                "title": title,
                "caption": title,
                "source_url": file_info["url"],
                "page_url": video.get("pageURL", ""),
                "mime": "video/mp4",
                "media_type": "VIDEO",
                "width": file_info.get("width"),
                "height": file_info.get("height"),
                "duration_sec": video.get("duration"),
                "license": "Pixabay Content License",
                "license_short_name": "Pixabay",
                "license_url": "https://pixabay.com/service/license-summary/",
                "artist": author,
                "attribution": author,
                "downloaded_from": "Pixabay API",
                "query": query,
            }
        )
    return results


def choose_pixabay_file(files: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    for key in ("medium", "small", "large", "tiny"):
        item = files.get(key)
        if item and item.get("url"):
            return item
    return None


def read_json_request(request: urllib.request.Request) -> dict[str, Any]:
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def download_with_limits(url: str, path: Path, max_bytes: int) -> int:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    temp_path = path.with_suffix(path.suffix + ".part")
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temp_path.open("wb") as handle:
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise RuntimeError(f"Remote file is {int(length) / 1024 / 1024:.1f} MB, above limit")
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise RuntimeError(f"Downloaded file exceeded {max_bytes / 1024 / 1024:.1f} MB limit")
                handle.write(chunk)
        temp_path.replace(path)
        return written
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def ensure_free_space(path: Path, min_free_gb: float) -> None:
    free = shutil.disk_usage(path).free / 1024 / 1024 / 1024
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.1f} GB free; required minimum is {min_free_gb:.1f} GB")


def title_from_url(url: str) -> str:
    path = urllib.parse.urlparse(url).path
    name = Path(urllib.parse.unquote(path)).stem
    return normalize_title(name)


def normalize_title(value: str) -> str:
    value = re.sub(r"[_-]+", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" ,.;:-")


def slugify(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value[:100] or "stock_video"


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
        raise SystemExit(130)
    except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
