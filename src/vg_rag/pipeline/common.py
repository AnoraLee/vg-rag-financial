"""Shared helpers for parsing LLM JSON outputs and merging retrieved chunks."""

from __future__ import annotations

from typing import Any

from vg_rag.schemas import DraftAnswer, ExtractedFact, RetrievedChunk
from vg_rag.verifier.calculator import parse_financial_number


def merge_chunks(
    existing: list[RetrievedChunk],
    incoming: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Append newly retrieved chunks while preserving order and deduplicating by chunk_id."""
    seen = {item.chunk.chunk_id for item in existing}
    merged = list(existing)
    for item in incoming:
        if item.chunk.chunk_id not in seen:
            seen.add(item.chunk.chunk_id)
            merged.append(item)
    return merged


def parse_draft_answer(payload: dict[str, Any]) -> DraftAnswer:
    """Safely convert a raw LLM JSON dictionary into a DraftAnswer model."""
    answer_text = str(payload.get("answer_text") or payload.get("answer") or "").strip()

    raw_numeric = payload.get("numeric_answer")
    numeric_answer: float | None = None
    if isinstance(raw_numeric, (int, float)) and not isinstance(raw_numeric, bool):
        numeric_answer = float(raw_numeric)
    elif isinstance(raw_numeric, str):
        numeric_answer = parse_financial_number(raw_numeric)

    unit = payload.get("unit")
    unit_str = None if unit in (None, "", "null") else str(unit)

    currency = payload.get("currency")
    currency_str = None if currency in (None, "", "null") else str(currency)

    formula = payload.get("formula")
    formula_str = None if formula in (None, "", "null") else str(formula)

    facts: list[ExtractedFact] = []
    raw_facts = payload.get("facts") or []
    if isinstance(raw_facts, list):
        for item in raw_facts:
            if not isinstance(item, dict):
                continue
            val = item.get("value")
            parsed_val: float | None
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                parsed_val = float(val)
            else:
                parsed_val = parse_financial_number(str(val)) if val is not None else None
            if parsed_val is None:
                continue
            facts.append(
                ExtractedFact(
                    label=str(item.get("label") or ""),
                    value=parsed_val,
                    raw_text=str(item.get("raw_text") or ""),
                    unit=None if item.get("unit") in (None, "", "null") else str(item.get("unit")),
                    currency=None
                    if item.get("currency") in (None, "", "null")
                    else str(item.get("currency")),
                    period=None
                    if item.get("period") in (None, "", "null")
                    else str(item.get("period")),
                    company=None
                    if item.get("company") in (None, "", "null")
                    else str(item.get("company")),
                    scope=None
                    if item.get("scope") in (None, "", "null")
                    else str(item.get("scope")),
                    chunk_id=str(item.get("chunk_id") or ""),
                )
            )

    raw_cited = payload.get("cited_chunk_ids") or []
    cited_ids = [str(cid) for cid in raw_cited if cid] if isinstance(raw_cited, list) else []
    if not cited_ids and facts:
        cited_ids = sorted({f.chunk_id for f in facts if f.chunk_id})

    reasoning = str(payload.get("reasoning") or "")

    return DraftAnswer(
        answer_text=answer_text,
        numeric_answer=numeric_answer,
        unit=unit_str,
        currency=currency_str,
        formula=formula_str,
        facts=facts,
        cited_chunk_ids=cited_ids,
        reasoning=reasoning,
    )
