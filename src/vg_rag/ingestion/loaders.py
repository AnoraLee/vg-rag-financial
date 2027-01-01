"""Financial field normalization and JSONL readers and writers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from vg_rag.schemas import DocumentChunk, EvalSample

_NOISE_UNITS_RE = re.compile(
    r"\b(?:usd|vnd|vnđ|eur|dollars?|millions?|billions?|thousands?|percent(?:age)?|"
    r"tỷ|triệu|nghìn|ngàn|đồng|approx\.?|approximately|about|around)\b|[$€₫%~]",
    re.IGNORECASE,
)


def _try_parse_numeric(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    # Strip currency symbols, scale words, and approx prefixes to verify the answer is numeric.
    stripped = _NOISE_UNITS_RE.sub(" ", text).strip()
    stripped = re.sub(r"\s+", " ", stripped).strip(" ,:;").removesuffix(".").strip()
    if not stripped:
        return None
    # Require the entire remaining text to be a single numeric token (reject prose answers).
    full_match = re.fullmatch(
        r"\(?\s*[-+]?\s*(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*\)?",
        stripped,
    )
    if not full_match or stripped.startswith("(") != stripped.endswith(")"):
        return None
    raw = full_match.group(0).replace(",", "").replace(" ", "")
    negative = raw.startswith("(") and raw.endswith(")")
    raw = raw.strip("()")
    try:
        num = float(raw)
        return -abs(num) if negative else num
    except ValueError:
        return None


def _first_non_empty(row: dict[str, Any], keys: list[str], default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _stringify_evidence(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = _first_non_empty(item, ["evidence_text", "evidence_text_full_page", "text", "content"], "")
                if text:
                    parts.append(str(text))
            elif item:
                parts.append(str(item))
        return "\n\n".join(parts)
    if isinstance(value, dict):
        return str(_first_non_empty(value, ["evidence_text", "text", "content"], json.dumps(value, ensure_ascii=False)))
    return str(value)


def _extract_year_int(val: Any) -> int | None:
    if val is None:
        return None
    match = re.search(r"(20[0-3]\d|199\d)", str(val))
    return int(match.group(1)) if match else None


def save_chunks_jsonl(chunks: list[DocumentChunk], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")


def load_chunks_jsonl(path: str | Path) -> list[DocumentChunk]:
    in_path = Path(path)
    chunks: list[DocumentChunk] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(DocumentChunk.model_validate_json(line))
    return chunks


def save_eval_samples_jsonl(samples: list[EvalSample], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(sample.model_dump_json() + "\n")


def load_eval_samples_jsonl(path: str | Path) -> list[EvalSample]:
    in_path = Path(path)
    samples: list[EvalSample] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                samples.append(EvalSample.model_validate_json(line))
    return samples
