"""Create curated training manifests with compact video prompts.

The raw Wikimedia captions are useful for attribution, but many are too long or
too archival for first LoRA tests. This script keeps the original metadata and
adds a short caption that is easier for video training loaders to consume.
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import re
import statistics
import sys
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


MOJIBAKE_REPLACEMENTS = {
    "вЂ“": "-",
    "вЂ”": "-",
    "вЂ™": "'",
    "вЂњ": '"',
    "вЂќ": '"',
    "вЂ¦": "...",
    "Г©": "e",
    "ГЁ": "e",
    "ГЎ": "a",
    "Г­": "i",
    "Гі": "o",
    "Гє": "u",
    "Г±": "n",
}

METADATA_PATTERNS = [
    r"\bpublished on\b",
    r"\bcopyright\b",
    r"\ball rights reserved\b",
    r"\bnewsreels in which\b",
    r"\bview/save archived\b",
    r"\bcommons:licensing\b",
    r"\bthis video is available\b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate training captions for LoRA smoke tests.")
    parser.add_argument("--train", default="data/manifests/train_multikeyframe.jsonl")
    parser.add_argument("--val", default="data/manifests/val_multikeyframe.jsonl")
    parser.add_argument("--train-output", default="data/manifests/train_curated.jsonl")
    parser.add_argument("--val-output", default="data/manifests/val_curated.jsonl")
    parser.add_argument("--report", default="outputs/data_curation_report.md")
    parser.add_argument("--overrides", default="configs/data/caption_overrides.json")
    parser.add_argument("--max-chars", type=int, default=220)
    parser.add_argument("--min-words", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    train = load_jsonl(ROOT / args.train)
    val = load_jsonl(ROOT / args.val)
    overrides = load_overrides(ROOT / args.overrides)

    curated_train, train_stats = curate_split(train, args.max_chars, args.min_words, "train", overrides)
    curated_val, val_stats = curate_split(val, args.max_chars, args.min_words, "val", overrides)

    train_path = (ROOT / args.train_output).resolve()
    val_path = (ROOT / args.val_output).resolve()
    report_path = (ROOT / args.report).resolve()
    for path in (train_path.parent, val_path.parent, report_path.parent):
        path.mkdir(parents=True, exist_ok=True)

    write_jsonl(train_path, curated_train)
    write_jsonl(val_path, curated_val)
    report_path.write_text(
        render_report(curated_train, curated_val, train_stats + val_stats, train_path, val_path),
        encoding="utf-8",
    )

    print(f"train_curated: {train_path}")
    print(f"val_curated: {val_path}")
    print(f"report: {report_path}")
    print(f"items: train={len(curated_train)} val={len(curated_val)}")
    return 0


def curate_split(
    items: list[dict[str, Any]],
    max_chars: int,
    min_words: int,
    split: str,
    overrides: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    curated: list[dict[str, Any]] = []
    stats: list[dict[str, Any]] = []
    for item in items:
        new_item = copy.deepcopy(item)
        original = str(item.get("caption") or "")
        caption, tags = curate_caption(original, item, max_chars, min_words, overrides)
        new_item["caption"] = caption
        new_item.setdefault("conditioning", {})["text"] = caption
        new_item.setdefault("curation", {})
        new_item["curation"].update(
            {
                "original_caption": original,
                "original_chars": len(original),
                "curated_chars": len(caption),
                "tags": tags,
                "caption_source": "heuristic",
            }
        )
        stats.append(
            {
                "split": split,
                "id": item.get("id", ""),
                "original_chars": len(original),
                "curated_chars": len(caption),
                "caption": caption,
                "tags": tags,
            }
        )
        curated.append(new_item)
    return curated, stats


def curate_caption(
    original: str,
    item: dict[str, Any],
    max_chars: int,
    min_words: int,
    overrides: dict[str, str],
) -> tuple[str, list[str]]:
    tags: list[str] = []
    override = overrides.get(str(item.get("id", "")))
    if override:
        return trim_caption(normalize_text(override), max_chars), ["manual_override"]

    text = normalize_text(original)
    if text != original:
        tags.append("normalized")
    if len(text) > 500:
        tags.append("long_original")

    candidate = preferred_text_region(text)
    candidate = remove_bracketed_notes(candidate)
    candidate = remove_metadata_phrases(candidate)
    candidate = normalize_text(candidate)

    sentence = choose_sentence(candidate, min_words)
    title = title_prompt(item)
    if not sentence:
        sentence = title
        tags.append("fallback_title")
    sentence = normalize_text(sentence)
    if should_prefer_title(sentence, title):
        sentence = title
        tags.append("prefer_title")
    elif should_add_title(sentence, title):
        sentence = f"{title}, {sentence[0].lower() + sentence[1:] if sentence else ''}"
        tags.append("title_added")
    sentence = trim_caption(sentence, max_chars)
    sentence = sentence.strip(" -\u2013\u2014,.;:")

    if word_count(sentence) < min_words:
        fallback = title
        if fallback and fallback.lower() not in sentence.lower():
            sentence = trim_caption(f"{sentence}, {fallback}", max_chars)
            tags.append("title_added")

    if has_metadata_smell(sentence):
        tags.append("metadata_smell")
    if contains_mojibake(sentence):
        tags.append("possible_mojibake")
    return sentence, sorted(set(tags))


def preferred_text_region(text: str) -> str:
    lowered = text.lower()
    for marker in ("synopsis:", "text:", "description:"):
        index = lowered.find(marker)
        if index >= 0:
            return text[index + len(marker) :]
    for marker in ("shotlist", "politics political", "you can roughly locate"):
        index = lowered.find(marker)
        if index > 80:
            text = text[:index]
    return text


def remove_metadata_phrases(text: str) -> str:
    text = re.sub(r"^video by\s+.*?\btext:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^from\s+.*?\bcatalog:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^newsreels in which.*?presented\.?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bPublished on\s+\d{1,2}\s+\w+\s+\d{4}\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bRunning time:\s*[^.]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bGenre:\s*[^.]+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bTitle:\s*", " ", text, flags=re.IGNORECASE)
    return text


def choose_sentence(text: str, min_words: int) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return ""
    scored = []
    for index, sentence in enumerate(sentences[:8]):
        words = word_count(sentence)
        if words < min_words:
            continue
        score = 100 - index * 8
        if has_metadata_smell(sentence):
            score -= 35
        if words > 45:
            score -= 20
        if contains_visual_noun(sentence):
            score += 15
        scored.append((score, sentence))
    if not scored:
        return sentences[0]
    return max(scored, key=lambda pair: pair[0])[1]


def split_sentences(text: str) -> list[str]:
    pieces = re.split(r"(?<=[.!?])\s+|\s+-\s+", text)
    return [normalize_text(piece.strip(" .;:-")) for piece in pieces if normalize_text(piece)]


def trim_caption(text: str, max_chars: int) -> str:
    text = normalize_text(text.strip(" .;:-"))
    if len(text) <= max_chars:
        return text
    trimmed = text[:max_chars].rsplit(" ", 1)[0].strip(" ,.;:-")
    return trimmed or text[:max_chars].strip(" ,.;:-")


def title_prompt(item: dict[str, Any]) -> str:
    source = item.get("source") or {}
    values = [
        source.get("source_url", ""),
        source.get("page_url", ""),
        item.get("clip_path", ""),
        item.get("id", ""),
    ]
    for value in values:
        title = title_from_value(str(value))
        if title:
            return title
    return "short documentary video"


def title_from_value(value: str) -> str:
    if not value:
        return ""
    parsed = urllib.parse.urlparse(value)
    name = Path(urllib.parse.unquote(parsed.path or value)).name
    name = re.sub(r"\.[A-Za-z0-9]+$", "", name)
    name = name.replace("File:", "")
    name = re.sub(r"^commons_\d+_", "", name)
    name = re.sub(r"[_-]+", " ", name)
    name = re.sub(r"\b\d{6,}\b", " ", name)
    name = re.sub(r"^\s*NPS\s*/\s*[^,]+,\s*", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip()
    if not name or len(name) < 4:
        return ""
    return normalize_text(name)


def should_prefer_title(sentence: str, title: str) -> bool:
    if not title:
        return False
    lowered = sentence.lower()
    weak_exact = {
        "taken from an automobile",
        "(june 1968) mp 457",
        "june 1968 mp 457",
        "nps/lian law",
    }
    if lowered in weak_exact:
        return True
    if has_metadata_smell(sentence) and contains_visual_noun(title):
        return True
    if word_count(sentence) < 5 and contains_visual_noun(title):
        return True
    return False


def should_add_title(sentence: str, title: str) -> bool:
    if not sentence or not title:
        return False
    lowered_sentence = sentence.lower()
    lowered_title = title.lower()
    if lowered_title in lowered_sentence or lowered_sentence in lowered_title:
        return False
    if word_count(sentence) <= 7 and word_count(title) >= 3:
        return True
    if not contains_visual_noun(sentence) and contains_visual_noun(title):
        return True
    return False


def remove_bracketed_notes(text: str) -> str:
    return re.sub(r"\[[^\]]{0,1200}\]", " ", text)


def normalize_text(value: str) -> str:
    text = html.unescape(value or "")
    for bad, good in MOJIBAKE_REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", " ").replace("\n", " ")
    text = text.replace("Thee-day", "Three-day")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def has_metadata_smell(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in METADATA_PATTERNS)


def contains_mojibake(text: str) -> bool:
    return any(token in text for token in ("вЂ", "Г", "Д", "Е"))


def contains_visual_noun(text: str) -> bool:
    lowered = text.lower()
    words = (
        "animal",
        "bird",
        "boat",
        "camera",
        "canyon",
        "carriage",
        "city",
        "cloud",
        "cow",
        "elephant",
        "field",
        "foal",
        "forest",
        "gazelle",
        "gorilla",
        "horse",
        "landscape",
        "lamb",
        "mountain",
        "moon",
        "national park",
        "ocean",
        "park",
        "people",
        "rain",
        "river",
        "road",
        "sheep",
        "squirrel",
        "street",
        "tree",
        "valley",
        "water",
        "waterfall",
    )
    return any(word in lowered for word in words)


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", text))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_overrides(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Caption overrides must be a JSON object: {path}")
    return {str(key): str(value) for key, value in data.items() if str(value).strip()}


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")


def render_report(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    stats: list[dict[str, Any]],
    train_path: Path,
    val_path: Path,
) -> str:
    original_lengths = [int(item["original_chars"]) for item in stats]
    curated_lengths = [int(item["curated_chars"]) for item in stats]
    tag_counts: dict[str, int] = {}
    for item in stats:
        for tag in item["tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    lines = [
        "# Data Curation Report",
        "",
        "## Summary",
        f"- Train examples: {len(train)}",
        f"- Validation examples: {len(val)}",
        f"- Train manifest: `{train_path.relative_to(ROOT).as_posix()}`",
        f"- Validation manifest: `{val_path.relative_to(ROOT).as_posix()}`",
        f"- Average original caption chars: {statistics.mean(original_lengths):.1f}",
        f"- Average curated caption chars: {statistics.mean(curated_lengths):.1f}",
        f"- Max original caption chars: {max(original_lengths) if original_lengths else 0}",
        f"- Max curated caption chars: {max(curated_lengths) if curated_lengths else 0}",
        "",
        "## Tags",
    ]
    if tag_counts:
        lines.extend(f"- {tag}: {count}" for tag, count in sorted(tag_counts.items()))
    else:
        lines.append("- none")
    lines.extend(["", "## Sample Curated Captions", "", "| Split | ID | Original Chars | Curated Caption | Tags |", "|---|---:|---:|---|---|"])
    for item in stats[:12]:
        caption = str(item["caption"]).replace("|", "\\|")
        tags = ", ".join(item["tags"]) or "-"
        lines.append(f"| {item['split']} | `{item['id']}` | {item['original_chars']} | {caption} | {tags} |")
    lines.extend(
        [
            "",
            "## Notes",
            "- Original captions and source attribution are preserved in each item's `curation.original_caption` and `source` fields.",
            "- This is a heuristic pass for cheap smoke training, not a final human-quality captioning system.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
