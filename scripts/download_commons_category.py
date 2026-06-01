"""Download licensed Wikimedia Commons videos from explicit categories.

This is stricter than keyword search: category membership gives cleaner
horse/equestrian candidates, while the usual size and disk limits keep the
local machine comfortable.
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
USER_AGENT = "video-ai-architecture-lab/0.1 (commons category dataset preparation)"
ALLOWED_LICENSE_PREFIXES = (
    "cc-by",
    "cc-by-sa",
    "cc-zero",
    "cc0",
    "pd",
    "public-domain",
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Commons videos from categories.")
    parser.add_argument("--categories", nargs="+", required=True, help="Commons category names.")
    parser.add_argument("--max-videos", type=int, default=12)
    parser.add_argument("--max-total-mb", type=float, default=400.0)
    parser.add_argument("--max-video-mb", type=float, default=80.0)
    parser.add_argument("--min-duration-sec", type=float, default=3.0)
    parser.add_argument("--min-free-gb", type=float, default=40.0)
    parser.add_argument("--output-dir", default="data/raw_videos/commons_horse_v2")
    parser.add_argument("--manifest", default="data/manifests/commons_horse_v2_raw.jsonl")
    parser.add_argument("--exclude-manifest", action="append", default=[], help="Existing JSONL manifests to skip.")
    parser.add_argument("--category-limit", type=int, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pause-sec", type=float, default=3.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = (ROOT / args.output_dir).resolve()
    manifest_path = (ROOT / args.manifest).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    seen_titles, seen_urls = load_seen([manifest_path, *[ROOT / value for value in args.exclude_manifest]])
    candidates = collect_candidates(args.categories, args.category_limit)
    selected: list[dict[str, Any]] = []
    max_video_bytes = int(args.max_video_mb * 1024 * 1024)
    for item in candidates:
        if len(selected) >= args.max_videos:
            break
        if item["title"] in seen_titles or item["source_url"] in seen_urls:
            continue
        if item["title"] in {entry["title"] for entry in selected}:
            continue
        if not is_allowed_license(item.get("license", "")):
            continue
        if int(item.get("size_bytes") or 0) <= 0 or int(item.get("size_bytes") or 0) > max_video_bytes:
            continue
        if float(item.get("duration_sec") or 0.0) < args.min_duration_sec:
            continue
        if not str(item.get("media_type", "")).upper().startswith("VIDEO"):
            continue
        selected.append(item)

    if not selected:
        print("No matching category videos found under the current limits.")
        return 1

    print(f"Selected {len(selected)} candidates:")
    for item in selected:
        print(
            f"- {item['title']} | {item['duration_sec']:.1f}s | "
            f"{item['size_mb']:.1f} MB | {item.get('license_short_name') or item.get('license')}"
        )
    if args.dry_run:
        print("Dry run complete; no files downloaded.")
        return 0

    total_downloaded = 0
    max_total_bytes = int(args.max_total_mb * 1024 * 1024)
    for item in selected:
        ensure_free_space(output_dir, args.min_free_gb)
        suffix = suffix_from_url(item["source_url"])
        local_path = output_dir / f"{slugify(item['title'])}{suffix}"
        if local_path.exists() and local_path.stat().st_size > 0:
            print(f"Already present: {local_path.name}")
        else:
            print(f"Downloading: {local_path.name} ({item['size_mb']:.1f} MB)")
            download_file(item["source_url"], local_path)
        size = local_path.stat().st_size
        if total_downloaded + size > max_total_bytes:
            local_path.unlink(missing_ok=True)
            print("Reached total download budget; stopping.")
            break
        total_downloaded += size
        item["local_path"] = str(local_path.relative_to(ROOT).as_posix())
        append_jsonl(manifest_path, item)
        time.sleep(args.pause_sec)

    print(f"Manifest: {manifest_path}")
    print(f"Downloaded this run: {total_downloaded / 1024 / 1024:.1f} MB")
    return 0


def collect_candidates(categories: list[str], limit: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for rank, category in enumerate(categories):
        titles = [title for title in category_members(normalize_category(category), limit) if title not in seen_titles]
        seen_titles.update(titles)
        for chunk in chunks(titles, 40):
            fetched = fetch_file_info(chunk)
            for item in fetched:
                item["category"] = normalize_category(category)
                item["category_rank"] = rank
            items.extend(fetched)
    return sorted(items, key=lambda item: (item.get("category_rank", 0), item.get("size_bytes") or 0))


def normalize_category(value: str) -> str:
    return value if value.startswith("Category:") else f"Category:{value}"


def category_members(category: str, limit: int) -> list[str]:
    titles: list[str] = []
    params = {
        "action": "query",
        "format": "json",
        "list": "categorymembers",
        "cmtitle": category,
        "cmnamespace": "6",
        "cmlimit": str(min(limit, 500)),
    }
    while len(titles) < limit:
        data = read_json(params)
        titles.extend(item["title"] for item in data.get("query", {}).get("categorymembers", []))
        cont = data.get("continue", {})
        if not cont or "cmcontinue" not in cont:
            break
        params["cmcontinue"] = cont["cmcontinue"]
    return titles[:limit]


def fetch_file_info(titles: list[str]) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "titles": "|".join(titles),
        "prop": "imageinfo",
        "iiprop": "url|size|mime|mediatype|extmetadata",
    }
    data = read_json(params)
    results: list[dict[str, Any]] = []
    for page in data.get("query", {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        metadata = info.get("extmetadata") or {}
        source_url = info.get("url", "")
        if not source_url:
            continue
        title = page.get("title", "")
        caption = text_value(metadata, "ImageDescription") or text_value(metadata, "ObjectName") or title
        size = int(info.get("size") or 0)
        results.append(
            {
                "id": slugify(title),
                "title": title,
                "caption": strip_html(caption),
                "source_url": source_url,
                "page_url": info.get("descriptionurl", ""),
                "mime": info.get("mime", ""),
                "media_type": info.get("mediatype", ""),
                "size_bytes": size,
                "size_mb": round(size / 1024 / 1024, 2),
                "width": info.get("width"),
                "height": info.get("height"),
                "duration_sec": float(info.get("duration") or 0.0),
                "license": strip_html(text_value(metadata, "License")),
                "license_short_name": strip_html(text_value(metadata, "LicenseShortName")),
                "license_url": strip_html(text_value(metadata, "LicenseUrl")),
                "usage_terms": strip_html(text_value(metadata, "UsageTerms")),
                "artist": strip_html(text_value(metadata, "Artist")),
                "attribution": strip_html(text_value(metadata, "Attribution")),
                "credit": strip_html(text_value(metadata, "Credit")),
                "downloaded_from": "Wikimedia Commons category API",
            }
        )
    return results


def read_json(params: dict[str, str]) -> dict[str, Any]:
    url = API_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 5:
                raise
            wait = 20 * (attempt + 1)
            print(f"Rate limited by Commons API; waiting {wait}s before retry...")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise
            wait = 8 * (attempt + 1)
            print(f"Network hiccup; waiting {wait}s before retry...")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def download_file(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    temp_path = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=90) as response, temp_path.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            temp_path.replace(path)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            temp_path.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def load_seen(paths: list[Path]) -> tuple[set[str], set[str]]:
    titles: set[str] = set()
    urls: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            titles.add(str(item.get("title") or ""))
            urls.add(str(item.get("source_url") or ""))
    return titles, urls


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def ensure_free_space(path: Path, min_free_gb: float) -> None:
    free = shutil.disk_usage(path).free / 1024 / 1024 / 1024
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.1f} GB free; required minimum is {min_free_gb:.1f} GB")


def is_allowed_license(value: str) -> bool:
    normalized = value.strip().lower()
    return any(normalized.startswith(prefix) for prefix in ALLOWED_LICENSE_PREFIXES)


def strip_html(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def text_value(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key) or {}
    return str(value.get("value") or "")


def slugify(value: str) -> str:
    value = value.removeprefix("File:")
    value = re.sub(r"\.[A-Za-z0-9]+$", "", value)
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    return value[:100] or "commons_video"


def suffix_from_url(url: str) -> str:
    suffix = Path(urllib.parse.urlparse(url).path).suffix
    return suffix if suffix else ".video"


def chunks(items: list[str], size: int) -> list[list[str]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


if __name__ == "__main__":
    raise SystemExit(main())
