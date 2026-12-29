"""Single-step Hybrid RAG baseline pipeline."""

from __future__ import annotations

import time

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.llm.prompts import BASELINE_QA_SYSTEM, build_baseline_prompt
from vg_rag.retrieval.hybrid_retriever import HybridRetriever
from vg_rag.schemas import RAGResult, RetrievalFilter, StepTrace

from .common import parse_draft_answer


class BaselineRAGPipeline:
    """Single retrieval + single LLM generation baseline without verification."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClientProtocol,
        top_k: int = 5,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k

    def run(
        self,
        question: str,
        sample_id: str = "",
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResult:
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(
            query=question,
            top_k=self.top_k,
            retrieval_filter=retrieval_filter,
        )
        prompt = build_baseline_prompt(question, chunks)
        raw = self.llm.generate_json(user_prompt=prompt, system_prompt=BASELINE_QA_SYSTEM)
        draft = parse_draft_answer(raw)
        latency = time.perf_counter() - t0

        trace = StepTrace(
            step=1,
            query=question,
            retrieved_chunk_ids=[c.chunk.chunk_id for c in chunks],
            draft=draft,
            action_taken="baseline_answer",
        )
        return RAGResult(
            sample_id=sample_id,
            mode="baseline",
            question=question,
            final_answer=draft.answer_text,
            final_numeric=draft.numeric_answer,
            final_unit=draft.unit,
            final_currency=draft.currency,
            cited_chunk_ids=draft.cited_chunk_ids,
            retrieved_chunk_ids=[c.chunk.chunk_id for c in chunks],
            verified=False,
            num_steps=1,
            latency_seconds=latency,
            self_corrected=False,
            steps=[trace],
        )
