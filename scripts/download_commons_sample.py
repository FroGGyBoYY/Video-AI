"""Download a small licensed video sample from Wikimedia Commons.

The script is intentionally conservative: it enforces per-file, total-size, and
free-disk limits, stores attribution metadata, and writes a JSONL manifest for
the rest of the pipeline.
"""

from __future__ import annotations

import argparse
import html
import json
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
API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "video-ai-architecture-lab/0.1 (local dataset preparation)"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
DEFAULT_QUERIES = [
    "filetype:video horse running",
    "filetype:video landscape nature",
    "filetype:video waterfall",
    "filetype:video city street",
    "filetype:video clouds timelapse",
    "filetype:video ocean waves",
    "filetype:video mountain landscape",
    "filetype:video train moving",
    "filetype:video traffic street",
    "filetype:video river flowing",
    "filetype:video forest walking",
    "filetype:video birds flying",
    "filetype:video boat water",
    "filetype:video snow landscape",
    "filetype:video flowers wind",
]
ALLOWED_LICENSE_PREFIXES = (
    "cc-by",
    "cc-by-sa",
    "cc-zero",
    "cc0",
    "pd",
    "public-domain",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a tiny Wikimedia Commons video dataset.")
    parser.add_argument("--queries", nargs="*", default=DEFAULT_QUERIES, help="Commons search queries.")
    parser.add_argument("--max-videos", type=int, default=6, help="Maximum videos to keep.")
    parser.add_argument("--max-total-mb", type=float, default=250.0, help="Maximum total download size.")
    parser.add_argument("--max-video-mb", type=float, default=60.0, help="Maximum single source video size.")
    parser.add_argument("--min-duration-sec", type=float, default=2.0, help="Skip shorter videos.")
    parser.add_argument("--min-free-gb", type=float, default=100.0, help="Stop if less disk space is free.")
    parser.add_argument("--search-limit", type=int, default=25, help="Results to inspect per query.")
    parser.add_argument("--output-dir", default="data/raw_videos/commons_test", help="Raw video directory.")
    parser.add_argument("--manifest", default="data/manifests/commons_raw.jsonl", help="Output JSONL manifest.")
    parser.add_argument("--dry-run", action="store_true", help="Only print candidates; do not download.")
    parser.add_argument("--pause-sec", type=float, default=4.0, help="Pause between successful downloads.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = (ROOT / args.output_dir).resolve()
    manifest_path = (ROOT / args.manifest).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    max_total_bytes = int(args.max_total_mb * 1024 * 1024)
    max_video_bytes = int(args.max_video_mb * 1024 * 1024)
    existing = load_manifest(manifest_path)
    existing_titles = {item.get("title") for item in existing}
    existing_urls = {item.get("source_url") for item in existing}

    selected: list[dict[str, Any]] = []
    for query in args.queries:
        for candidate in search_commons(query, args.search_limit):
            if len(selected) >= args.max_videos:
                break
            title = candidate.get("title")
            source_url = candidate.get("source_url")
            size = int(candidate.get("size_bytes") or 0)
            if title in existing_titles or source_url in existing_urls:
                continue
            if title in {item.get("title") for item in selected}:
                continue
            if not is_allowed_license(candidate.get("license", "")):
                continue
            if size <= 0 or size > max_video_bytes:
                continue
            duration = float(candidate.get("duration_sec") or 0.0)
            if duration < args.min_duration_sec:
                continue
            if not str(candidate.get("media_type", "")).upper().startswith("VIDEO"):
                continue
            selected.append(candidate)
        if len(selected) >= args.max_videos:
            break

    if not selected:
        print("No matching videos found under the current limits.")
        return 1

    print(f"Selected {len(selected)} candidates:")
    for item in selected:
        print(
            f"- {item['title']} | {item['size_mb']:.1f} MB | "
            f"{item.get('license_short_name') or item.get('license')}"
        )

    if args.dry_run:
        print("Dry run complete; no files downloaded.")
        return 0

    total_downloaded = 0
    new_items: list[dict[str, Any]] = []
    for item in selected:
        ensure_free_space(output_dir, args.min_free_gb)
        size = int(item.get("size_bytes") or 0)
        if total_downloaded + size > max_total_bytes:
            print("Reached total download budget; stopping.")
            break
        suffix = suffix_from_url(item["source_url"])
        local_name = f"{slugify(item['title'])}{suffix}"
        local_path = output_dir / local_name
        item["local_path"] = str(local_path.relative_to(ROOT).as_posix())
        if local_path.exists() and local_path.stat().st_size > 0:
            print(f"Already present: {local_path.name}")
        else:
            print(f"Downloading: {local_path.name} ({item['size_mb']:.1f} MB)")
            download_file(item["source_url"], local_path)
        total_downloaded += local_path.stat().st_size
        new_items.append(item)
        with manifest_path.open("a", encoding="utf-8") as handle:
            for item in new_items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        existing_titles.add(item.get("title"))
        existing_urls.add(item.get("source_url"))
        new_items.clear()
        time.sleep(args.pause_sec)
    print(f"Manifest: {manifest_path}")
    print(f"Downloaded this run: {total_downloaded / 1024 / 1024:.1f} MB")
    return 0


def search_commons(query: str, limit: int) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": "6",
        "gsrlimit": str(limit),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|mediatype|extmetadata",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    data = read_json(url)
    pages = data.get("query", {}).get("pages", {})
    results: list[dict[str, Any]] = []
    for page in pages.values():
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        metadata = info.get("extmetadata") or {}
        title = page.get("title", "")
        source_url = info.get("url", "")
        caption = text_value(metadata, "ImageDescription") or text_value(metadata, "ObjectName") or title
        license_name = text_value(metadata, "License")
        result = {
            "id": slugify(title),
            "title": title,
            "caption": strip_html(caption),
            "source_url": source_url,
            "page_url": info.get("descriptionurl", ""),
            "mime": info.get("mime", ""),
            "media_type": info.get("mediatype", ""),
            "size_bytes": int(info.get("size") or 0),
            "size_mb": round((int(info.get("size") or 0) / 1024 / 1024), 2),
            "width": info.get("width"),
            "height": info.get("height"),
            "duration_sec": info.get("duration"),
            "license": strip_html(license_name),
            "license_short_name": strip_html(text_value(metadata, "LicenseShortName")),
            "license_url": strip_html(text_value(metadata, "LicenseUrl")),
            "usage_terms": strip_html(text_value(metadata, "UsageTerms")),
            "artist": strip_html(text_value(metadata, "Artist")),
            "attribution": strip_html(text_value(metadata, "Attribution")),
            "credit": strip_html(text_value(metadata, "Credit")),
            "downloaded_from": "Wikimedia Commons API",
            "query": query,
        }
        results.append(result)
    return sorted(results, key=lambda item: (item.get("size_bytes") or 0))


def read_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=45) as response:
        return json.loads(response.read().decode("utf-8"))


def download_file(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    temp_path = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response, temp_path.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
            temp_path.replace(path)
            return
        except urllib.error.HTTPError as exc:
            if temp_path.exists():
                temp_path.unlink()
            if exc.code != 429 or attempt == 4:
                raise
            wait = 15 * (attempt + 1)
            print(f"Rate limited by server; waiting {wait}s before retry...")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError):
            if temp_path.exists():
                temp_path.unlink()
            if attempt == 4:
                raise
            wait = 5 * (attempt + 1)
            print(f"Network hiccup; waiting {wait}s before retry...")
            time.sleep(wait)


def load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def ensure_free_space(path: Path, min_free_gb: float) -> None:
    free = shutil.disk_usage(path).free / 1024 / 1024 / 1024
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.1f} GB free; required minimum is {min_free_gb:.1f} GB")


def text_value(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key)
    if isinstance(value, dict):
        return str(value.get("value", ""))
    return ""


def strip_html(value: str) -> str:
    text = html.unescape(value or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def is_allowed_license(value: str) -> bool:
    normalized = value.strip().lower()
    return any(normalized.startswith(prefix) for prefix in ALLOWED_LICENSE_PREFIXES)


def suffix_from_url(url: str) -> str:
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    return suffix if suffix in {".mp4", ".webm", ".ogv", ".ogg"} else ".video"


def slugify(value: str) -> str:
    value = value.replace("File:", "")
    value = re.sub(r"\.[A-Za-z0-9]+$", "", value)
    value = re.sub(r"[^A-Za-z0-9а-яА-ЯёЁ_-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value[:96] or "commons_video"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
