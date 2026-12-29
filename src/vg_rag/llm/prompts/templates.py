"""Bilingual (EN/VI) prompt templates and evidence formatting helpers."""

from __future__ import annotations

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
    "Extract every numeric fact directly from the provided evidence chunks with its exact chunk_id, "
    "unit, currency, period, company, and scope (consolidated/separate). "
    "If calculation is needed, provide an explicit numeric arithmetic expression in `formula` "
    "(e.g. `(1250 - 1000) / 1000 * 100`) using ONLY numbers from `facts`. "
    "Do not invent numbers. Respond ONLY with a valid JSON object matching the schema."
)

REFINE_WITH_VERIFIER_SYSTEM = (
    "You are a verifiable financial analyst revising a previous draft answer based on strict "
    "rule-based verification errors (R1-R5). Fix every listed violation using ONLY the updated "
    "evidence chunks. Preserve exact chunk_id citations, units, currency, periods, and scope. "
    "If a symbolic computed value is provided for `formula`, check whether the operands are correct "
    "and use the exact verified arithmetic result. Respond ONLY with a valid JSON object."
)

_DRAFT_JSON_SCHEMA = """{
  "answer_text": "Concise final answer with unit and period.",
  "numeric_answer": 123.45,
  "unit": "millions|billions|thousands|ones|percent|ratio|null",
  "currency": "USD|VND|EUR|null",
  "formula": "(a - b) / b * 100 or null",
  "facts": [
    {
      "label": "Revenue FY2022",
      "value": 1234.5,
      "raw_text": "1,234.5",
      "unit": "millions",
      "currency": "USD",
      "period": "FY2022",
      "company": "Company Name",
      "scope": "consolidated",
      "chunk_id": "exact_chunk_id_from_evidence"
    }
  ],
  "cited_chunk_ids": ["exact_chunk_id_from_evidence"],
  "reasoning": "Brief grounded reasoning."
}"""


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
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        f"Return JSON matching:\n{_DRAFT_JSON_SCHEMA}"
    )


def build_decompose_prompt(question: str, max_sub_queries: int = 3) -> str:
    return (
        f"Financial question: {question}\n\n"
        f"Generate up to {max_sub_queries} targeted retrieval queries covering entity, period, "
        "statement section, or footnote needed to answer the question.\n"
        'Return JSON: {"sub_queries": ["query 1", "query 2"]}'
    )


def build_extract_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    evidence = format_evidence_chunks(chunks)
    return (
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence}\n\n"
        "Extract grounded facts and compute the answer. Copy `chunk_id` verbatim from the headers.\n"
        f"Return JSON matching:\n{_DRAFT_JSON_SCHEMA}"
    )


def build_refine_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    previous_draft: DraftAnswer,
    verification: VerificationResult,
) -> str:
    evidence = format_evidence_chunks(chunks)
    prev_json = previous_draft.model_dump_json(indent=2)
    computed_note = (
        f"\nSymbolic Python calculator result for previous formula: {verification.computed_value}\n"
        if verification.computed_value is not None
        else ""
    )
    return (
        f"Question: {question}\n\n"
        f"Updated Evidence:\n{evidence}\n\n"
        f"Previous Draft:\n{prev_json}\n\n"
        f"Verification Errors To Fix:\n{verification.feedback_prompt}\n"
        f"{computed_note}\n"
        f"Produce a corrected JSON answer matching:\n{_DRAFT_JSON_SCHEMA}"
    )
