"""End-to-end offline tests for Baseline, Multi-Step, and VG-RAG pipelines."""

from __future__ import annotations

from typing import Any

import pytest

from vg_rag.config import VerifierRulesConfig
from vg_rag.eval import summarize_results
from vg_rag.pipeline import BaselineRAGPipeline, MultiStepRAGPipeline, VerifierGuidedRAGPipeline
from vg_rag.schemas import (
    ChunkMetadata,
    DocumentChunk,
    EvalSample,
    RetrievalFilter,
    RetrievedChunk,
)
from vg_rag.verifier import RuleBasedVerifier


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls: list[tuple[str, RetrievalFilter | None]] = []

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, retrieval_filter))
        if retrieval_filter and retrieval_filter.note_ref:
            matched = [c for c in self._chunks if c.chunk.metadata.note_ref == retrieval_filter.note_ref]
            if matched:
                return matched[:top_k] if top_k else matched
        return [c for c in self._chunks if c.chunk.metadata.note_ref is None][: (top_k or 5)]


class _SequenceLLM:
    def __init__(self, json_responses: list[dict[str, Any]]) -> None:
        self._responses = list(json_responses)
        self.calls = 0

    def generate(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        return str(self.generate_json(user_prompt, system_prompt, temperature, max_tokens))

    def generate_json(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def test_vg_rag_auto_corrects_r4_only_failure() -> None:
    chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="c1",
                text="FY2023 Consolidated Revenue: 1,250 million USD. FY2022 Revenue: 1,000 million USD.",
                metadata=ChunkMetadata(company="Acme", year=2023, scope="consolidated", unit="millions", currency="USD"),
            ),
            score=0.95,
        )
    ]
    retriever = _FakeRetriever(chunks)
    # LLM makes an arithmetic mistake (30% instead of 25%) on grounded facts
    llm = _SequenceLLM(
        [
            {
                "answer_text": "30% growth",
                "numeric_answer": 30.0,
                "unit": "percent",
                "currency": "USD",
                "formula": "(1250 - 1000) / 1000 * 100",
                "facts": [
                    {"label": "Rev2023", "value": 1250, "unit": "millions", "currency": "USD", "chunk_id": "c1"},
                    {"label": "Rev2022", "value": 1000, "unit": "millions", "currency": "USD", "chunk_id": "c1"},
                ],
                "cited_chunk_ids": ["c1"],
            }
        ]
    )
    verifier = RuleBasedVerifier(VerifierRulesConfig(auto_correct_r4_only=True))
    pipeline = VerifierGuidedRAGPipeline(retriever=retriever, llm=llm, verifier=verifier, max_steps=3)  # type: ignore[arg-type]

    res = pipeline.run("What was consolidated revenue growth % in FY2023 vs FY2022?", sample_id="s1")
    assert res.verified is True
    assert res.self_corrected is True
    assert res.final_numeric == pytest.approx(25.0)
    assert res.num_steps == 2
    assert llm.calls == 1  # No extra LLM call needed for deterministic R4 repair


def test_vg_rag_re_retrieves_missing_note_14_and_refines() -> None:
    chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="c_main",
                text="Total debt in FY2023 was 500 million USD. See Note 14 for details.",
                metadata=ChunkMetadata(company="Acme", year=2023, scope="consolidated", unit="millions", currency="USD"),
            ),
            score=0.9,
        ),
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="c_note14",
                text="Note 14: Short-term debt maturing in 2024 is 120 million USD.",
                metadata=ChunkMetadata(
                    company="Acme",
                    year=2023,
                    scope="consolidated",
                    section="notes",
                    note_ref="note_14",
                    unit="millions",
                    currency="USD",
                ),
            ),
            score=0.88,
        ),
    ]
    retriever = _FakeRetriever(chunks)
    llm = _SequenceLLM(
        [
            {
                "answer_text": "500 million USD",
                "numeric_answer": 500.0,
                "unit": "millions",
                "currency": "USD",
                "facts": [{"label": "Total Debt", "value": 500, "unit": "millions", "currency": "USD", "chunk_id": "c_main"}],
                "cited_chunk_ids": ["c_main"],
            },
            {
                "answer_text": "120 million USD",
                "numeric_answer": 120.0,
                "unit": "millions",
                "currency": "USD",
                "facts": [{"label": "Short-term Debt", "value": 120, "unit": "millions", "currency": "USD", "chunk_id": "c_note14"}],
                "cited_chunk_ids": ["c_note14"],
            },
        ]
    )
    verifier = RuleBasedVerifier()
    pipeline = VerifierGuidedRAGPipeline(retriever=retriever, llm=llm, verifier=verifier, max_steps=3)  # type: ignore[arg-type]

    res = pipeline.run(
        "What is the short-term debt maturing per Note 14 in FY2023 (in millions USD)?",
        sample_id="s2",
        known_company="Acme",
    )
    assert res.verified is True
    assert res.self_corrected is True
    assert res.final_numeric == pytest.approx(120.0)
    assert "c_note14" in res.retrieved_chunk_ids
    assert any(f is not None and f.note_ref == "note_14" for _, f in retriever.calls)


def test_baseline_and_multistep_pipelines_and_metrics() -> None:
    chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(chunk_id="c1", text="Revenue 2023: 1,250 million USD."),
            score=0.9,
        )
    ]
    retriever = _FakeRetriever(chunks)
    base_llm = _SequenceLLM([{"answer_text": "1,250 million USD", "numeric_answer": 1250.0, "cited_chunk_ids": ["c1"]}])
    base_res = BaselineRAGPipeline(retriever=retriever, llm=base_llm).run("Revenue 2023?", sample_id="q1")  # type: ignore[arg-type]
    assert base_res.mode == "baseline"
    assert base_res.final_numeric == pytest.approx(1250.0)

    ms_llm = _SequenceLLM(
        [
            {"sub_queries": ["Acme revenue 2023", "Acme income statement 2023"]},
            {"answer_text": "1,250 million USD", "numeric_answer": 1250.0, "cited_chunk_ids": ["c1"]},
        ]
    )
    ms_res = MultiStepRAGPipeline(retriever=retriever, llm=ms_llm, max_steps=2).run("Revenue 2023?", sample_id="q1")  # type: ignore[arg-type]
    assert ms_res.mode == "multistep"
    assert ms_res.num_steps == 2

    samples = [
        EvalSample(
            sample_id="q1",
            dataset="financebench",
            question="Revenue 2023?",
            gold_answer="$1,250 million",
            gold_numeric=1250.0,
            gold_evidence_ids=["c1"],
        )
    ]
    summary = summarize_results(samples, [base_res])
    assert summary["numeric_accuracy"] == pytest.approx(1.0)
    assert summary["mean_evidence_recall"] == pytest.approx(1.0)
