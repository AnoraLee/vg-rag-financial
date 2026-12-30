"""Bilingual (EN/VI) prompt templates and evidence formatting helpers."""

from __future__ import annotations

import json

from vg_rag.schemas import DraftAnswer, RetrievedChunk, VerificationResult

BASELINE_QA_SYSTEM = (
    "You are a precise financial analyst. Answer the question strictly using the provided "
    "financial report excerpts. Always state the exact unit, currency, and reporting period. "
    "Respond ONLY with a valid JSON object matching the requested schema."
)

DECOMPOSE_QUERY_SYSTEM = (
    "You are a financial research planner. Break a complex financial question into 1 to 3 "
    "concise search queries needed to locate the exact tables, footnotes, periods, or line items. "
    "Respond ONLY with a valid JSON object: {\"sub_queries\": [\"...\"]}."
)

EXTRACT_AND_ANSWER_SYSTEM = (
    "You are a verifiable financial analyst working on audited financial statements and footnotes. "
    "Extract ONLY the 1 to 3 key numeric facts directly needed to answer the question (max 3 facts), "
    "each with its exact chunk_id, unit, currency, and value. "
    "If calculation is needed, provide an explicit numeric arithmetic expression in `formula` "
    "(e.g. `(1250 - 1000) / 1000 * 100`) using ONLY numbers from `facts`. "
    "Do not dump entire tables or invent numbers. Respond ONLY with a valid JSON object."
)

REFINE_WITH_VERIFIER_SYSTEM = (
    "You are a verifiable financial analyst revising a previous draft answer based on strict "
    "rule-based verification errors (R1-R5). Fix every listed violation using ONLY the updated "
    "evidence chunks. Preserve exact chunk_id citations, units, currency, periods, and scope. "
    "If a symbolic computed value is provided for `formula`, check whether the operands are correct "
    "and use the exact verified arithmetic result. Respond ONLY with a valid JSON object."
)

_DRAFT_FIELD_SPEC = """Return a single compact JSON object containing ONLY these keys:
- answer_text (string): concise direct answer including the final number, unit, and reporting period.
- numeric_answer (number or null): final numeric value if applicable, else null.
- unit (string or null): one of "millions", "billions", "thousands", "ones", "percent", "ratio", or null.
- currency (string or null): currency code such as "USD", "VND", "EUR", or null.
- formula (string or null): numeric arithmetic expression using only numbers from facts, or null.
- facts (array of AT MOST 3 objects): include ONLY the 1-3 key facts needed to answer the question. Each object has keys: label (str), value (number), unit (str|null), currency (str|null), chunk_id (exact chunk_id from Evidence headers).
- cited_chunk_ids (array of strings): exact chunk_id values from the Evidence headers used.
- reasoning (string): 1 concise sentence (max 40 words) grounded in the Evidence.

Do NOT copy placeholder text or list unrelated table rows; derive every value and chunk_id from the Evidence above."""


def format_evidence_chunks(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit metadata headers for citation and rule checking."""
    if not chunks:
        return "(No evidence chunks retrieved.)"

    blocks: list[str] = []
    for item in chunks:
        meta = item.chunk.metadata
        header_parts = [f"chunk_id={item.chunk.chunk_id}"]
        if meta.company:
            header_parts.append(f"company={meta.company}")
        if meta.period:
            header_parts.append(f"period={meta.period}")
        elif meta.year is not None:
            header_parts.append(f"year={meta.year}")
        if meta.scope:
            header_parts.append(f"scope={meta.scope}")
        if meta.section:
            header_parts.append(f"section={meta.section}")
        if meta.note_ref:
            header_parts.append(f"note_ref={meta.note_ref}")
        if meta.unit:
            header_parts.append(f"unit={meta.unit}")
        if meta.currency:
            header_parts.append(f"currency={meta.currency}")
        header = " | ".join(header_parts)
        blocks.append(f"[{header}]\n{item.chunk.text.strip()}")
    return "\n\n---\n\n".join(blocks)


def build_baseline_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    evidence = format_evidence_chunks(chunks)
    return (
        f"Evidence:\n{evidence}\n\n"
        f"Question: {question}\n\n"
        f"{_DRAFT_FIELD_SPEC}"
    )


def build_decompose_prompt(question: str, max_sub_queries: int = 3) -> str:
    return (
        f"Financial question: {question}\n\n"
        f"Generate up to {max_sub_queries} targeted retrieval queries covering entity, period, "
        "statement section, or footnote needed to answer the question.\n"
        'Return a JSON object with a single key "sub_queries" containing a list of query strings.'
    )


def build_extract_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    evidence = format_evidence_chunks(chunks)
    return (
        f"Evidence:\n{evidence}\n\n"
        f"Question: {question}\n\n"
        "Extract grounded facts from the Evidence above and compute the answer.\n"
        f"{_DRAFT_FIELD_SPEC}"
    )


def build_refine_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    previous_draft: DraftAnswer,
    verification: VerificationResult,
) -> str:
    evidence = format_evidence_chunks(chunks)
    prev_summary = json.dumps(
        {
            "answer_text": previous_draft.answer_text,
            "numeric_answer": previous_draft.numeric_answer,
            "unit": previous_draft.unit,
            "currency": previous_draft.currency,
            "formula": previous_draft.formula,
            "cited_chunk_ids": previous_draft.cited_chunk_ids,
        },
        ensure_ascii=False,
    )
    computed_note = (
        f"\nSymbolic Python calculator result for previous formula: {verification.computed_value}\n"
        if verification.computed_value is not None
        else ""
    )
    return (
        f"Updated Evidence:\n{evidence}\n\n"
        f"Question: {question}\n\n"
        f"Previous Draft Summary: {prev_summary}\n\n"
        f"Verification Errors To Fix:\n{verification.feedback_prompt}\n"
        f"{computed_note}\n"
        "Revise the answer to fix every listed error.\n"
        f"{_DRAFT_FIELD_SPEC}"
    )
