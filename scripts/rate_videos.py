"""Run a tiny local UI for human preference ratings on generated videos.

The goal is to collect a simple JSONL preference dataset before building a
real reward model or DPO-style training loop. It uses only the Python standard
library so it works on a clean machine.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import time
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
RATINGS_PATH = ROOT / "data" / "feedback" / "video_ratings.jsonl"

DEFAULT_PROMPT = (
    "A realistic cinematic horse with exactly four legs running naturally "
    "through a green valley, smooth camera movement, golden hour, stable "
    "anatomy, no extra legs."
)

KNOWN_VIDEOS: tuple[tuple[str, str, str], ...] = (
    (
        "base-no-lora",
        "Base model",
        "outputs/runpod_inference_base_no_lora/prompt-0001-base-no-lora.mp4",
    ),
    (
        "lora-20",
        "LoRA 20 steps",
        "outputs/runpod_inference_lora_20steps/prompt-0001-lora-20steps.mp4",
    ),
    (
        "lora-100",
        "LoRA 100 steps",
        "outputs/runpod_inference_lora_100steps/prompt-0001-lora-100steps.mp4",
    ),
    (
        "horse-300",
        "Horse LoRA 300 steps",
        "outputs/runpod_inference_lora_horse_300steps/prompt-0001-lora-horse-300steps.mp4",
    ),
    (
        "horse-wide-600",
        "Horse wide LoRA 600 steps",
        "outputs/runpod_inference_lora_horse_wide_600steps/prompt-0001-lora-horse-wide-600steps.mp4",
    ),
    (
        "horse-segments-1000",
        "Horse segments LoRA 1000 steps",
        "outputs/runpod_inference_lora_horse_segments_1000steps/prompt-0001-lora-horse-segments-1000steps.mp4",
    ),
)

ISSUE_TAGS = (
    "best",
    "realistic",
    "camera_good",
    "four_legs_ok",
    "extra_legs",
    "bad_anatomy",
    "flicker",
    "bad_motion",
    "prompt_miss",
    "low_quality",
)


@dataclass(slots=True)
class RatedVideo:
    id: str
    label: str
    path: str
    url: str
    size_mb: float


def safe_relative_path(path: Path, root: Path = ROOT) -> str:
    resolved = path.resolve()
    root_resolved = root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes project root: {path}")
    return resolved.relative_to(root_resolved).as_posix()


def media_url(relative_path: str) -> str:
    return "/media/" + quote(relative_path, safe="/")


def discover_videos(include_all: bool = False) -> list[RatedVideo]:
    videos: list[RatedVideo] = []
    seen: set[str] = set()

    for video_id, label, rel_path in KNOWN_VIDEOS:
        path = ROOT / rel_path
        if not path.exists():
            continue
        safe_path = safe_relative_path(path)
        seen.add(safe_path)
        videos.append(
            RatedVideo(
                id=video_id,
                label=label,
                path=safe_path,
                url=media_url(safe_path),
                size_mb=round(path.stat().st_size / (1024 * 1024), 2),
            )
        )

    scan_roots = [ROOT / "outputs"]
    if include_all:
        candidates = scan_roots[0].rglob("*.mp4")
    else:
        candidates = (
            p
            for p in scan_roots[0].rglob("*.mp4")
            if "runpod_inference" in p.as_posix()
            or "inference_lora" in p.as_posix()
        )

    for path in sorted(candidates):
        safe_path = safe_relative_path(path)
        if safe_path in seen:
            continue
        stem = re.sub(r"[^a-zA-Z0-9]+", "-", path.stem).strip("-").lower()
        suffix = abs(hash(safe_path)) % 100000
        videos.append(
            RatedVideo(
                id=f"{stem}-{suffix}",
                label=path.parent.name,
                path=safe_path,
                url=media_url(safe_path),
                size_mb=round(path.stat().st_size / (1024 * 1024), 2),
            )
        )
    return videos


def load_ratings() -> list[dict[str, Any]]:
    if not RATINGS_PATH.exists():
        return []
    ratings = []
    for line in RATINGS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ratings.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return ratings


def append_rating(payload: dict[str, Any]) -> dict[str, Any]:
    RATINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "schema_version": 1,
        "task": "text-to-video-human-preference",
        "prompt": str(payload.get("prompt", "")).strip(),
        "winner": payload.get("winner"),
        "ranking": payload.get("ranking", []),
        "tags": payload.get("tags", {}),
        "scores": payload.get("scores", {}),
        "notes": str(payload.get("notes", "")).strip(),
    }
    with RATINGS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Video Preference Rating</title>
  <style>
    :root {
      --bg: #0f1115;
      --panel: #171a21;
      --panel-2: #20242d;
      --text: #f2f4f8;
      --muted: #aab2c0;
      --line: #323846;
      --accent: #66d9a3;
      --warn: #f6c177;
      --bad: #ff8a8a;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, Segoe UI, Arial, sans-serif;
      letter-spacing: 0;
    }
    header {
      padding: 20px 24px 12px;
      border-bottom: 1px solid var(--line);
      background: #11141a;
      position: sticky;
      top: 0;
      z-index: 2;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 22px;
      font-weight: 700;
    }
    .sub {
      color: var(--muted);
      font-size: 14px;
    }
    main {
      padding: 20px 24px 36px;
      max-width: 1500px;
      margin: 0 auto;
    }
    .prompt-box, .notes-box {
      width: 100%;
      min-height: 72px;
      resize: vertical;
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      font-size: 14px;
      line-height: 1.45;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin: 14px 0 20px;
    }
    button {
      border: 1px solid var(--line);
      border-radius: 7px;
      background: var(--panel-2);
      color: var(--text);
      padding: 9px 12px;
      font-size: 14px;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #07120c;
      font-weight: 700;
    }
    button.ghost:hover, button.primary:hover { filter: brightness(1.08); }
    .status { color: var(--muted); font-size: 14px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }
    .card {
      border: 1px solid var(--line);
      border-radius: 8px;
      background: var(--panel);
      overflow: hidden;
    }
    .card-head {
      padding: 12px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      border-bottom: 1px solid var(--line);
    }
    .label {
      font-weight: 700;
      font-size: 15px;
      overflow-wrap: anywhere;
    }
    .meta {
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }
    video {
      display: block;
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #05070a;
    }
    .controls {
      padding: 12px;
      display: grid;
      gap: 12px;
    }
    .row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    .row label {
      color: var(--muted);
      font-size: 13px;
    }
    input[type="number"] {
      width: 64px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 7px;
      background: #11141a;
      color: var(--text);
    }
    .tags {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .tag {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 8px;
      border: 1px solid var(--line);
      border-radius: 6px;
      color: var(--muted);
      font-size: 12px;
      background: #131720;
    }
    .winner {
      color: var(--accent);
      font-weight: 700;
    }
    .bad { color: var(--bad); }
    .section-title {
      margin: 22px 0 8px;
      font-size: 15px;
      font-weight: 700;
    }
    .saved {
      margin-top: 14px;
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #121720;
      color: var(--muted);
      font-size: 13px;
    }
  </style>
</head>
<body>
  <header>
    <h1>Video Preference Rating</h1>
    <div class="sub">Pick the best generation, rank candidates, and mark anatomy/motion issues.</div>
  </header>
  <main>
    <div class="section-title">Prompt being judged</div>
    <textarea id="prompt" class="prompt-box"></textarea>
    <div class="toolbar">
      <button class="primary" id="save">Save rating</button>
      <button class="ghost" id="reload">Reload videos</button>
      <span class="status" id="status">Loading...</span>
    </div>
    <div class="grid" id="grid"></div>
    <div class="section-title">Notes</div>
    <textarea id="notes" class="notes-box" placeholder="Example: horse-wide-600 has better camera, but still creates extra legs in frame 2."></textarea>
    <div class="saved" id="saved">No ratings loaded yet.</div>
  </main>
  <script>
    const TAGS = __TAGS__;
    const DEFAULT_PROMPT = __DEFAULT_PROMPT__;
    let videos = [];

    const el = (id) => document.getElementById(id);
    el("prompt").value = DEFAULT_PROMPT;

    function tagId(videoId, tag) {
      return `tag-${videoId}-${tag}`;
    }

    function renderVideos() {
      const grid = el("grid");
      grid.innerHTML = "";
      if (!videos.length) {
        grid.innerHTML = "<p class='bad'>No generated videos found in outputs/runpod_inference*.</p>";
        return;
      }
      videos.forEach((video, index) => {
        const card = document.createElement("section");
        card.className = "card";
        card.innerHTML = `
          <div class="card-head">
            <div class="label">${video.label}</div>
            <div class="meta">${video.size_mb} MB</div>
          </div>
          <video src="${video.url}" controls loop muted preload="metadata"></video>
          <div class="controls">
            <div class="row">
              <label>Rank</label>
              <input type="number" min="1" max="${videos.length}" value="${index + 1}" data-rank="${video.id}" />
              <label class="winner"><input type="radio" name="winner" value="${video.id}" ${index === 0 ? "checked" : ""} /> winner</label>
            </div>
            <div class="tags">
              ${TAGS.map(tag => `
                <label class="tag">
                  <input type="checkbox" id="${tagId(video.id, tag)}" data-video="${video.id}" data-tag="${tag}" />
                  ${tag}
                </label>
              `).join("")}
            </div>
          </div>
        `;
        grid.appendChild(card);
      });
    }

    async function loadVideos() {
      const response = await fetch("/api/videos");
      videos = await response.json();
      renderVideos();
      await loadRatings();
      el("status").textContent = `${videos.length} videos ready`;
    }

    async function loadRatings() {
      const response = await fetch("/api/ratings");
      const ratings = await response.json();
      el("saved").textContent = `Saved ratings: ${ratings.length}. Output: data/feedback/video_ratings.jsonl`;
    }

    function collectPayload() {
      const ranking = videos.map(video => {
        const rankInput = document.querySelector(`[data-rank="${video.id}"]`);
        return {
          id: video.id,
          label: video.label,
          path: video.path,
          rank: Number(rankInput.value || 999),
        };
      }).sort((a, b) => a.rank - b.rank);

      const winner = document.querySelector('input[name="winner"]:checked')?.value || null;
      const tags = {};
      document.querySelectorAll("input[data-video][data-tag]").forEach(input => {
        if (!input.checked) return;
        const videoId = input.dataset.video;
        if (!tags[videoId]) tags[videoId] = [];
        tags[videoId].push(input.dataset.tag);
      });

      const scores = {};
      videos.forEach(video => {
        const rank = ranking.find(item => item.id === video.id)?.rank ?? 999;
        scores[video.id] = Math.max(0, videos.length + 1 - rank);
      });

      return {
        prompt: el("prompt").value,
        winner,
        ranking,
        tags,
        scores,
        notes: el("notes").value,
      };
    }

    async function saveRating() {
      el("status").textContent = "Saving...";
      const response = await fetch("/api/rate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(collectPayload()),
      });
      if (!response.ok) {
        el("status").textContent = "Save failed";
        return;
      }
      await loadRatings();
      el("status").textContent = "Saved";
    }

    el("save").addEventListener("click", saveRating);
    el("reload").addEventListener("click", loadVideos);
    loadVideos().catch(err => {
      el("status").textContent = String(err);
    });
  </script>
</body>
</html>
"""


class RatingHandler(BaseHTTPRequestHandler):
    include_all = False

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html()
            return
        if parsed.path == "/api/videos":
            self.send_json([asdict(video) for video in discover_videos(self.include_all)])
            return
        if parsed.path == "/api/ratings":
            self.send_json(load_ratings())
            return
        if parsed.path.startswith("/media/"):
            self.send_media(parsed.path.removeprefix("/media/"))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/rate":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            record = append_rating(payload)
        except Exception as exc:  # noqa: BLE001 - API should return a readable error.
            self.send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self.send_json({"ok": True, "record": record})

    def send_html(self) -> None:
        page = HTML.replace("__TAGS__", json.dumps(ISSUE_TAGS))
        page = page.replace("__DEFAULT_PROMPT__", json.dumps(DEFAULT_PROMPT))
        body = page.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_media(self, encoded_path: str) -> None:
        relative = unquote(encoded_path)
        path = (ROOT / relative).resolve()
        try:
            if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
        except ValueError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        total = path.stat().st_size
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        range_header = self.headers.get("Range")
        start = 0
        end = total - 1
        status = HTTPStatus.OK

        if range_header:
            match = re.match(r"bytes=(\d+)-(\d*)", range_header)
            if match:
                start = int(match.group(1))
                if match.group(2):
                    end = min(int(match.group(2)), total - 1)
                status = HTTPStatus.PARTIAL_CONTENT

        if start >= total or end < start:
            self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            return

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.end_headers()

        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[rating-ui] {self.address_string()} - {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Include every mp4 under outputs, not only generated inference results.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    RatingHandler.include_all = args.include_all
    server = ThreadingHTTPServer((args.host, args.port), RatingHandler)
    print(f"Video rating UI: http://{args.host}:{args.port}")
    print(f"Ratings will be saved to: {RATINGS_PATH}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
