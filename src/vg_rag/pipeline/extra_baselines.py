"""Two baselines from the proposal's method table that the repo did not have yet.

- Closed-book LLM: the model answers from its own knowledge. No retrieval, no final check.
- Oracle Retrieval: the model is handed the gold evidence instead of retrieved chunks, and
  the same rule verifier then decides whether the answer stands.

Single-pass RAG + Verifier needs no new class: it is `VerifierGuidedRAGPipeline` with
`max_steps=1` (see `configs/experiments/single_pass_verified.yaml`).
"""

from __future__ import annotations

import time

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.llm.prompts import EXTRACT_AND_ANSWER_SYSTEM, build_extract_prompt
from vg_rag.schemas import DocumentChunk, EvalSample, RAGResult, RetrievedChunk, StepTrace
from vg_rag.verifier.engine import RuleBasedVerifier
from vg_rag.verifier.rules import extract_query_requirements

from .common import parse_draft_answer

CLOSED_BOOK_SYSTEM = (
    "You are a precise financial analyst. No documents are provided. "
    "Answer the question from your own knowledge. "
    "Respond ONLY with a valid JSON object."
)

_CLOSED_BOOK_FIELD_SPEC = """Return a single compact JSON object containing ONLY these keys:
- answer_text (string): concise direct answer including the final number, unit, and reporting period.
- numeric_answer (number or null): final numeric value if applicable, else null.
- unit (string or null): one of "millions", "billions", "thousands", "ones", "percent", "ratio", or null.
- currency (string or null): currency code such as "USD", "VND", "EUR", or null."""


def build_closed_book_prompt(question: str) -> str:
    return f"Question: {question}\n\n{_CLOSED_BOOK_FIELD_SPEC}"


def gold_chunks_by_sample(
    samples: list[EvalSample],
    chunks: list[DocumentChunk],
) -> dict[str, list[DocumentChunk]]:
    """Map each sample_id to the gold evidence chunks listed in its `gold_evidence_ids`."""
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    return {
        sample.sample_id: [by_id[cid] for cid in sample.gold_evidence_ids if cid in by_id]
        for sample in samples
    }


class ClosedBookPipeline:
    """One LLM call on the bare question: no retrieval and no final check."""

    def __init__(self, llm: LLMClientProtocol) -> None:
        self.llm = llm

    def run(self, question: str, sample_id: str = "", **_: object) -> RAGResult:
        t0 = time.perf_counter()
        raw = self.llm.generate_json(
            user_prompt=build_closed_book_prompt(question),
            system_prompt=CLOSED_BOOK_SYSTEM,
        )
        draft = parse_draft_answer(raw)
        latency = time.perf_counter() - t0

        trace = StepTrace(step=1, query=question, draft=draft, action_taken="closed_book_answer")
        return RAGResult(
            sample_id=sample_id,
            mode="closed_book",
            question=question,
            final_answer=draft.answer_text,
            final_numeric=draft.numeric_answer,
            final_unit=draft.unit,
            final_currency=draft.currency,
            cited_chunk_ids=[],
            retrieved_chunk_ids=[],
            verified=False,
            num_steps=1,
            latency_seconds=latency,
            self_corrected=False,
            steps=[trace],
        )


class OracleRetrievalPipeline:
    """Gold evidence in place of retrieval, then one LLM call and the final rule check.

    It uses the same prompt as the first step of `VerifierGuidedRAGPipeline`, so the only
    difference from Single-pass RAG + Verifier is where the evidence comes from.
    """

    def __init__(
        self,
        llm: LLMClientProtocol,
        verifier: RuleBasedVerifier,
        gold_chunks: dict[str, list[DocumentChunk]],
    ) -> None:
        self.llm = llm
        self.verifier = verifier
        self.gold_chunks = gold_chunks

    def run(
        self,
        question: str,
        sample_id: str = "",
        known_company: str | None = None,
    ) -> RAGResult:
        t0 = time.perf_counter()
        evidence = [
            RetrievedChunk(chunk=chunk, score=1.0, retrieval_source="oracle")
            for chunk in self.gold_chunks.get(sample_id, [])
        ]
        raw = self.llm.generate_json(
            user_prompt=build_extract_prompt(question, evidence),
            system_prompt=EXTRACT_AND_ANSWER_SYSTEM,
        )
        draft = parse_draft_answer(raw)
        requirements = extract_query_requirements(question, known_company=known_company)
        verification = self.verifier.verify(requirements, draft, evidence)
        latency = time.perf_counter() - t0

        trace = StepTrace(
            step=1,
            query=question,
            retrieved_chunk_ids=[item.chunk.chunk_id for item in evidence],
            draft=draft,
            verification=verification,
            action_taken="oracle_extract_verify",
        )
        return RAGResult(
            sample_id=sample_id,
            mode="oracle",
            question=question,
            final_answer=draft.answer_text,
            final_numeric=draft.numeric_answer,
            final_unit=draft.unit,
            final_currency=draft.currency,
            cited_chunk_ids=draft.cited_chunk_ids,
            retrieved_chunk_ids=[item.chunk.chunk_id for item in evidence],
            # With no evidence in hand, nothing can count as verified.
            verified=verification.passed and bool(evidence),
            num_steps=1,
            latency_seconds=latency,
            self_corrected=False,
            steps=[trace],
        )
