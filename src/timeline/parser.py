"""Timeline parser with a tiny YAML subset fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import TimelineSpec


class TimelineParseError(ValueError):
    """Raised when a timeline config cannot be parsed."""


def load_timeline(path: str | Path) -> TimelineSpec:
    """Load a timeline from JSON or the project's simple YAML subset."""
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = parse_yaml_like(text)
    if not isinstance(data, dict):
        raise TimelineParseError("Timeline root must be a mapping")
    return TimelineSpec.from_mapping(data, source_path=config_path)


def parse_yaml_like(text: str) -> dict[str, Any]:
    """Parse the small YAML subset used by our configs.

    The fallback supports nested mappings, lists of mappings, scalars, inline
    lists, and folded or literal block strings. It is intentionally narrow; for
    full YAML install PyYAML and replace this function at the boundary.
    """
    tokens, block_values = _tokenize(text)
    if not tokens:
        return {}
    value, index = _parse_block(tokens, 0, tokens[0][0], block_values)
    if index != len(tokens):
        raise TimelineParseError(f"Unexpected trailing content near: {tokens[index][1]}")
    if not isinstance(value, dict):
        raise TimelineParseError("Top-level YAML value must be a mapping")
    return value


def _tokenize(text: str) -> tuple[list[tuple[int, str]], dict[str, str]]:
    lines = text.splitlines()
    tokens: list[tuple[int, str]] = []
    block_values: dict[str, str] = {}
    index = 0
    block_index = 0

    while index < len(lines):
        raw = lines[index].rstrip()
        index += 1
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        content = raw[indent:]
        if content.endswith(": >") or content.endswith(": |"):
            style = content[-1]
            key = content[:-2].rstrip()
            if key.endswith(":"):
                key = key[:-1].rstrip()
            block_lines: list[str] = []
            while index < len(lines):
                next_raw = lines[index].rstrip()
                if not next_raw.strip():
                    block_lines.append("")
                    index += 1
                    continue
                next_indent = len(next_raw) - len(next_raw.lstrip(" "))
                if next_indent <= indent:
                    break
                block_lines.append(next_raw)
                index += 1
            normalized = _normalize_block(block_lines, folded=(style == ">"))
            placeholder = f"__BLOCK_{block_index}__"
            block_index += 1
            block_values[placeholder] = normalized
            tokens.append((indent, f"{key}: {placeholder}"))
        else:
            tokens.append((indent, content))
    return tokens, block_values


def _normalize_block(lines: list[str], folded: bool) -> str:
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return ""
    min_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    stripped = [line[min_indent:].strip() for line in lines]
    if folded:
        return " ".join(line for line in stripped if line)
    return "\n".join(stripped)


def _parse_block(
    tokens: list[tuple[int, str]],
    index: int,
    indent: int,
    block_values: dict[str, str],
) -> tuple[Any, int]:
    if index >= len(tokens):
        return {}, index
    if tokens[index][1].startswith("- "):
        return _parse_list(tokens, index, indent, block_values)
    return _parse_mapping(tokens, index, indent, block_values)


def _parse_list(
    tokens: list[tuple[int, str]],
    index: int,
    indent: int,
    block_values: dict[str, str],
) -> tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(tokens):
        current_indent, content = tokens[index]
        if current_indent != indent or not content.startswith("- "):
            break
        item_content = content[2:].strip()
        index += 1
        if not item_content:
            if index < len(tokens) and tokens[index][0] > indent:
                item, index = _parse_block(tokens, index, tokens[index][0], block_values)
            else:
                item = None
        elif _looks_like_key_value(item_content):
            key, value = _split_key_value(item_content)
            item = {key: _parse_scalar(value, block_values)}
            if index < len(tokens) and tokens[index][0] > indent:
                nested, index = _parse_block(tokens, index, tokens[index][0], block_values)
                if isinstance(nested, dict):
                    item.update(nested)
                else:
                    raise TimelineParseError("List mapping continuation must be a mapping")
        else:
            item = _parse_scalar(item_content, block_values)
        items.append(item)
    return items, index


def _parse_mapping(
    tokens: list[tuple[int, str]],
    index: int,
    indent: int,
    block_values: dict[str, str],
) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    while index < len(tokens):
        current_indent, content = tokens[index]
        if current_indent != indent or content.startswith("- "):
            break
        if not _looks_like_key_value(content):
            raise TimelineParseError(f"Expected key/value at: {content}")
        key, value = _split_key_value(content)
        index += 1
        if value == "":
            if index < len(tokens) and tokens[index][0] > indent:
                child, index = _parse_block(tokens, index, tokens[index][0], block_values)
                mapping[key] = child
            else:
                mapping[key] = {}
        else:
            mapping[key] = _parse_scalar(value, block_values)
    return mapping, index


def _looks_like_key_value(value: str) -> bool:
    return ":" in value and not value.startswith(("'", '"'))


def _split_key_value(value: str) -> tuple[str, str]:
    key, raw = value.split(":", 1)
    return key.strip(), raw.strip()


def _parse_scalar(value: str, block_values: dict[str, str]) -> Any:
    if value in block_values:
        return block_values[value]
    if value in {"", "null", "None", "~"}:
        return None
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip(), block_values) for part in inner.split(",")]
    try:
        if any(char in value for char in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value
