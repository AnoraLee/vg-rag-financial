"""Ingestion loaders and table-aware financial chunker."""

from .chunker import chunk_financial_text, extract_metadata_from_text
from .loaders import (
    load_chunks_jsonl,
    load_eval_samples_jsonl,
    load_financebench,
    load_ocr_annual_financials,
    load_vietfintab,
    save_chunks_jsonl,
    save_eval_samples_jsonl,
)

__all__ = [
    "chunk_financial_text",
    "extract_metadata_from_text",
    "load_chunks_jsonl",
    "load_eval_samples_jsonl",
    "load_financebench",
    "load_ocr_annual_financials",
    "load_vietfintab",
    "save_chunks_jsonl",
    "save_eval_samples_jsonl",
]
