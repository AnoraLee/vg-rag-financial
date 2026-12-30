"""HuggingFace dataset loaders normalized to DocumentChunk and EvalSample schemas."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from vg_rag.schemas import ChunkMetadata, DocumentChunk, EvalSample

from .chunker import chunk_financial_text

_NUM_EXTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9_])\(?\s*[-+]?\s*[$€₫]?\s*"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*%?\s*\)?(?![A-Za-z0-9_])"
)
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
    stripped = re.sub(r"\s+", " ", stripped).strip(" .,:;")
    if not stripped:
        return None
    # Require the entire remaining text to be a single numeric token (reject prose answers).
    full_match = re.fullmatch(
        r"\(?\s*[-+]?\s*(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*\)?",
        stripped,
    )
    if not full_match:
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


def load_financebench(
    limit: int | None = None,
    split: str = "train",
    max_chars: int = 3600,
) -> tuple[list[DocumentChunk], list[EvalSample]]:
    """Load `PatronusAI/financebench` and normalize into chunks and eval samples."""
    from datasets import load_dataset

    ds = load_dataset("PatronusAI/financebench", split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    chunks: list[DocumentChunk] = []
    samples: list[EvalSample] = []

    for idx, row in enumerate(ds):
        sample_id = str(_first_non_empty(row, ["financebench_id", "id"], f"fb_{idx:04d}"))
        company = str(_first_non_empty(row, ["company", "entity"], ""))
        doc_name = str(_first_non_empty(row, ["doc_name", "document_name"], sample_id))
        question = str(_first_non_empty(row, ["question", "query"], ""))
        answer = str(_first_non_empty(row, ["answer", "gold_answer"], ""))
        year = _extract_year_int(_first_non_empty(row, ["doc_period", "year", "doc_name"], None))
        evidence_raw = _first_non_empty(row, ["evidence", "evidence_text", "context"], "")
        evidence_text = _stringify_evidence(evidence_raw)

        doc_id = f"financebench_{doc_name}_{sample_id}".replace(" ", "_").replace("/", "_")
        base_meta = ChunkMetadata(
            dataset="financebench",
            doc_id=doc_id,
            company=company,
            year=year,
            period=f"FY{year}" if year else None,
        )
        doc_chunks = chunk_financial_text(
            text=evidence_text,
            doc_id=doc_id,
            base_metadata=base_meta,
            max_chars=max_chars,
        )
        chunks.extend(doc_chunks)

        samples.append(
            EvalSample(
                sample_id=sample_id,
                dataset="financebench",
                question=question,
                gold_answer=answer,
                gold_numeric=_try_parse_numeric(answer),
                company=company or None,
                year=year,
                gold_evidence_ids=[c.chunk_id for c in doc_chunks],
                metadata={"doc_name": doc_name, "question_type": row.get("question_type")},
            )
        )

    return chunks, samples


def load_vietfintab(
    limit: int | None = None,
    split: str = "train",
    max_chars: int = 3600,
) -> tuple[list[DocumentChunk], list[EvalSample]]:
    """Load `VietFinTabGroup/VietFinTab` and normalize into chunks and eval samples."""
    from datasets import load_dataset

    ds = load_dataset("VietFinTabGroup/VietFinTab", split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    chunks: list[DocumentChunk] = []
    samples: list[EvalSample] = []

    for idx, row in enumerate(ds):
        sample_id = str(_first_non_empty(row, ["id", "sample_id", "uid"], f"vft_{idx:04d}"))
        company = str(_first_non_empty(row, ["company", "ticker", "stock_code", "symbol"], ""))
        year = _extract_year_int(_first_non_empty(row, ["year", "period", "fiscal_year"], None))
        table_text = _stringify_evidence(
            _first_non_empty(row, ["table", "table_markdown", "context", "markdown", "content", "text"], "")
        )
        question = str(_first_non_empty(row, ["question", "query", "instruction"], ""))
        answer = str(_first_non_empty(row, ["answer", "gold_answer", "output", "response"], ""))

        doc_id = f"vietfintab_{company or 'unknown'}_{sample_id}".replace(" ", "_").replace("/", "_")
        base_meta = ChunkMetadata(
            dataset="vietfintab",
            doc_id=doc_id,
            company=company,
            year=year,
            currency="VND",
            is_table=True,
        )
        doc_chunks = chunk_financial_text(
            text=table_text,
            doc_id=doc_id,
            base_metadata=base_meta,
            max_chars=max_chars,
        )
        chunks.extend(doc_chunks)

        if question:
            samples.append(
                EvalSample(
                    sample_id=sample_id,
                    dataset="vietfintab",
                    question=question,
                    gold_answer=answer,
                    gold_numeric=_try_parse_numeric(answer),
                    company=company or None,
                    year=year,
                    gold_evidence_ids=[c.chunk_id for c in doc_chunks],
                )
            )

    return chunks, samples


def load_ocr_annual_financials(
    limit: int | None = None,
    split: str = "train",
    max_chars: int = 3600,
) -> tuple[list[DocumentChunk], list[EvalSample]]:
    """Load `vduydong/ocr_annual_financials` and normalize OCR pages into chunks."""
    from datasets import load_dataset

    ds = load_dataset("vduydong/ocr_annual_financials", split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    chunks: list[DocumentChunk] = []
    samples: list[EvalSample] = []

    for idx, row in enumerate(ds):
        sample_id = str(_first_non_empty(row, ["id", "doc_id", "filename"], f"ocr_{idx:04d}"))
        company = str(_first_non_empty(row, ["company", "ticker", "symbol", "stock_code"], ""))
        year = _extract_year_int(_first_non_empty(row, ["year", "fiscal_year", "filename"], None))
        page_raw = _first_non_empty(row, ["page", "page_number"], None)
        page_num = int(page_raw) if isinstance(page_raw, (int, float)) else None
        text = _stringify_evidence(
            _first_non_empty(row, ["text", "ocr_text", "markdown", "content", "extracted_text"], "")
        )

        doc_id = f"ocr_{company or 'unknown'}_{sample_id}".replace(" ", "_").replace("/", "_")
        base_meta = ChunkMetadata(
            dataset="ocr_annual_financials",
            doc_id=doc_id,
            company=company,
            year=year,
            page=page_num,
            currency="VND",
        )
        doc_chunks = chunk_financial_text(
            text=text,
            doc_id=doc_id,
            base_metadata=base_meta,
            max_chars=max_chars,
        )
        chunks.extend(doc_chunks)

        question = str(_first_non_empty(row, ["question", "query"], ""))
        answer = str(_first_non_empty(row, ["answer", "gold_answer"], ""))
        if question:
            samples.append(
                EvalSample(
                    sample_id=sample_id,
                    dataset="ocr_annual_financials",
                    question=question,
                    gold_answer=answer,
                    gold_numeric=_try_parse_numeric(answer),
                    company=company or None,
                    year=year,
                    gold_evidence_ids=[c.chunk_id for c in doc_chunks],
                )
            )

    return chunks, samples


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
