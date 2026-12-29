"""Evaluation metrics and batch runner."""

from .metrics import evidence_recall, extract_numeric_answer, numerical_match, summarize_results
from .runner import (
    compare_runs,
    format_summary_markdown,
    load_results_jsonl,
    run_evaluation,
    save_results_jsonl,
)

__all__ = [
    "compare_runs",
    "evidence_recall",
    "extract_numeric_answer",
    "format_summary_markdown",
    "load_results_jsonl",
    "numerical_match",
    "run_evaluation",
    "save_results_jsonl",
    "summarize_results",
]
