"""Multi-step RAG pipeline with query decomposition (without rule-based verifier)."""

from __future__ import annotations

import time

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.llm.prompts import (
    DECOMPOSE_QUERY_SYSTEM,
    EXTRACT_AND_ANSWER_SYSTEM,
    build_decompose_prompt,
    build_extract_prompt,
)
from vg_rag.retrieval.hybrid_retriever import HybridRetriever
from vg_rag.schemas import RAGResult, RetrievalFilter, RetrievedChunk, StepTrace

from .common import merge_chunks, parse_draft_answer


class MultiStepRAGPipeline:
    """Iterative retrieval via LLM query decomposition without verification feedback."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClientProtocol,
        top_k: int = 5,
        max_steps: int = 3,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.max_steps = max(1, max_steps)

    def _decompose(self, question: str) -> list[str]:
        prompt = build_decompose_prompt(question, max_sub_queries=self.max_steps)
        data = self.llm.generate_json(user_prompt=prompt, system_prompt=DECOMPOSE_QUERY_SYSTEM)
        sub_queries = data.get("sub_queries")
        if isinstance(sub_queries, list):
            cleaned = [str(q).strip() for q in sub_queries if str(q).strip()]
            if cleaned:
                return cleaned[: self.max_steps]
        return [question]

    def run(
        self,
        question: str,
        sample_id: str = "",
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResult:
        t0 = time.perf_counter()
        sub_queries = self._decompose(question)
        evidence_pool: list[RetrievedChunk] = []
        steps: list[StepTrace] = []

        for idx, sub_q in enumerate(sub_queries, start=1):
            hits = self.retriever.retrieve(
                query=sub_q,
                top_k=self.top_k,
                retrieval_filter=retrieval_filter,
            )
            evidence_pool = merge_chunks(evidence_pool, hits)
            steps.append(
                StepTrace(
                    step=idx,
                    query=sub_q,
                    retrieved_chunk_ids=[c.chunk.chunk_id for c in hits],
                    action_taken="decompose_retrieve",
                )
            )

        extract_prompt = build_extract_prompt(question, evidence_pool)
        raw = self.llm.generate_json(
            user_prompt=extract_prompt,
            system_prompt=EXTRACT_AND_ANSWER_SYSTEM,
        )
        draft = parse_draft_answer(raw)
        if steps:
            steps[-1].draft = draft
            steps[-1].action_taken = "decompose_retrieve_and_synthesize"

        latency = time.perf_counter() - t0
        return RAGResult(
            sample_id=sample_id,
            mode="multistep",
            question=question,
            final_answer=draft.answer_text,
            final_numeric=draft.numeric_answer,
            final_unit=draft.unit,
            final_currency=draft.currency,
            cited_chunk_ids=draft.cited_chunk_ids,
            retrieved_chunk_ids=[c.chunk.chunk_id for c in evidence_pool],
            verified=False,
            num_steps=len(steps),
            latency_seconds=latency,
            self_corrected=False,
            steps=steps,
        )
