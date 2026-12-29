"""Prompt templates for Baseline, Multi-Step, and Verifier-Guided RAG pipelines."""

from .templates import (
    BASELINE_QA_SYSTEM,
    DECOMPOSE_QUERY_SYSTEM,
    EXTRACT_AND_ANSWER_SYSTEM,
    REFINE_WITH_VERIFIER_SYSTEM,
    build_baseline_prompt,
    build_decompose_prompt,
    build_extract_prompt,
    build_refine_prompt,
    format_evidence_chunks,
)

__all__ = [
    "BASELINE_QA_SYSTEM",
    "DECOMPOSE_QUERY_SYSTEM",
    "EXTRACT_AND_ANSWER_SYSTEM",
    "REFINE_WITH_VERIFIER_SYSTEM",
    "build_baseline_prompt",
    "build_decompose_prompt",
    "build_extract_prompt",
    "build_refine_prompt",
    "format_evidence_chunks",
]
