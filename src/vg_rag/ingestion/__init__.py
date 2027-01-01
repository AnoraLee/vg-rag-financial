"""Ingestion module: Bronze crawlers, Silver cleaners, Gold profiler, and chunker."""

from .chunker import chunk_financial_text, extract_metadata_from_text
from .cleaner import (
    clean_financial_text,
    content_hash,
    deduplicate_documents,
    detect_number_locale,
    html_tables_to_markdown,
    load_staged_docs_jsonl,
    reconstruct_vietfintab_table,
    save_quarantine_jsonl,
    save_staged_docs_jsonl,
    stage_financebench_from_raw,
    stage_ocr_annual_financials_from_raw,
    stage_vietfintab_from_raw,
    validate_document,
)
from .crawler import (
    FINANCEBENCH_REPO,
    OCR_ANNUAL_REPO,
    VIETFINTAB_REPO,
    crawl_financebench,
    crawl_ocr_annual_financials,
    crawl_vietfintab,
)
from .loaders import (
    load_chunks_jsonl,
    load_eval_samples_jsonl,
    save_chunks_jsonl,
    save_eval_samples_jsonl,
)
from .profiler import format_profile_markdown, profile_dataset, split_eval_samples

__all__ = [
    "FINANCEBENCH_REPO",
    "OCR_ANNUAL_REPO",
    "VIETFINTAB_REPO",
    "chunk_financial_text",
    "clean_financial_text",
    "content_hash",
    "crawl_financebench",
    "crawl_ocr_annual_financials",
    "crawl_vietfintab",
    "deduplicate_documents",
    "detect_number_locale",
    "extract_metadata_from_text",
    "format_profile_markdown",
    "html_tables_to_markdown",
    "load_chunks_jsonl",
    "load_eval_samples_jsonl",
    "load_staged_docs_jsonl",
    "profile_dataset",
    "reconstruct_vietfintab_table",
    "save_chunks_jsonl",
    "save_eval_samples_jsonl",
    "save_quarantine_jsonl",
    "save_staged_docs_jsonl",
    "split_eval_samples",
    "stage_financebench_from_raw",
    "stage_ocr_annual_financials_from_raw",
    "stage_vietfintab_from_raw",
    "validate_document",
]
