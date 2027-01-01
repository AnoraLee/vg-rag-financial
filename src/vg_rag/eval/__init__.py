"""Evaluation metrics and batch runner."""

from .metrics import evidence_recall, extract_numeric_answer, numerical_match, summarize_results
from .naming import (
    build_comparison_report_name,
    build_run_name,
    format_display_labels,
    infer_split_from_eval_path,
    parse_run_name,
    sanitize_slug,
)
from .runner import (
    compare_runs,
    format_summary_markdown,
    load_results_jsonl,
    run_evaluation,
    save_results_jsonl,
)

__all__ = [
    "build_comparison_report_name",
    "build_run_name",
    "compare_runs",
    "evidence_recall",
    "extract_numeric_answer",
    "format_display_labels",
    "format_summary_markdown",
    "infer_split_from_eval_path",
    "load_results_jsonl",
    "numerical_match",
    "parse_run_name",
    "run_evaluation",
    "sanitize_slug",
    "save_results_jsonl",
    "summarize_results",
]
