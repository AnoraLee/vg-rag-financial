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


def test_vg_rag_stops_early_on_exhausted_re_retrieve() -> None:
    chunks = [
        RetrievedChunk(
            chunk=DocumentChunk(
                chunk_id="c_main",
                text="Total debt in FY2023 was 500 million USD. See Note 14 for details.",
                metadata=ChunkMetadata(
                    company="Acme",
                    year=2023,
                    scope="consolidated",
                    unit="millions",
                    currency="USD",
                ),
            ),
            score=0.9,
        )
    ]
    retriever = _FakeRetriever(chunks)
    llm = _SequenceLLM(
        [
            {
                "answer_text": "500 million USD",
                "numeric_answer": 500.0,
                "unit": "millions",
                "currency": "USD",
                "facts": [
                    {
                        "label": "Total Debt",
                        "value": 500,
                        "unit": "millions",
                        "currency": "USD",
                        "chunk_id": "c_main",
                    }
                ],
                "cited_chunk_ids": ["c_main"],
            }
        ]
    )
    verifier = RuleBasedVerifier()
    pipeline = VerifierGuidedRAGPipeline(
        retriever=retriever,
        llm=llm,  # type: ignore[arg-type]
        verifier=verifier,
        max_steps=4,
    )

    res = pipeline.run(
        "What is the short-term debt maturing per Note 14 in FY2023 (in millions USD)?",
        sample_id="s_exhaust",
        known_company="Acme",
    )
    assert res.verified is False
    assert res.num_steps == 2
    assert res.steps[-1].action_taken == "re_retrieve_exhausted"
    assert llm.calls == 1


def test_openai_client_disables_ollama_thinking_and_uses_json_mode() -> None:
    from types import SimpleNamespace

    from vg_rag.config import LLMConfig
    from vg_rag.llm import OpenAICompatibleLLMClient

    cfg = LLMConfig(
        provider="ollama",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="qwen3:4b",
        disable_thinking=True,
        num_ctx=6144,
        repeat_penalty=1.1,
    )
    client = OpenAICompatibleLLMClient(cfg)
    captured: dict[str, Any] = {}

    def _fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer_text": "ok"}'))]
        )

    client._client.chat.completions.create = _fake_create  # type: ignore[method-assign]
    parsed = client.generate_json("Return JSON")
    assert parsed == {"answer_text": "ok"}
    assert captured["reasoning_effort"] == "none"
    assert captured["extra_body"] == {
        "think": False,
        "options": {"num_ctx": 6144, "repeat_penalty": 1.1},
    }
    assert captured["response_format"] == {"type": "json_object"}
    assert not captured["messages"][-1]["content"].startswith("/no_think")


def test_openai_client_retries_on_internal_server_error() -> None:
    from types import SimpleNamespace

    import httpx
    import openai

    from vg_rag.config import LLMConfig
    from vg_rag.llm import OpenAICompatibleLLMClient

    cfg = LLMConfig(
        provider="ollama",
        base_url="http://localhost:11434/v1",
        api_key="ollama",
        model="qwen3:4b",
        temperature=0.1,
        max_tokens=768,
    )
    client = OpenAICompatibleLLMClient(cfg)
    calls: list[dict[str, Any]] = []

    def _flaky_create(**kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        if len(calls) == 1:
            req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
            resp = httpx.Response(500, request=req)
            raise openai.InternalServerError("token repeat limit reached", response=resp, body=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer_text": "1577"}'))]
        )

    client._client.chat.completions.create = _flaky_create  # type: ignore[method-assign]
    parsed = client.generate_json("Extract CapEx")
    assert parsed == {"answer_text": "1577"}
    assert len(calls) == 2
    assert calls[1]["temperature"] == pytest.approx(0.25)
    assert calls[1]["max_tokens"] == 512


def test_summarize_results_ignores_prose_gold_answers() -> None:
    from vg_rag.schemas import RAGResult

    samples = [
        EvalSample(
            sample_id="num1",
            dataset="financebench",
            question="CapEx FY2018?",
            gold_answer="$1577.00",
            gold_numeric=1577.0,
        ),
        EvalSample(
            sample_id="prose1",
            dataset="financebench",
            question="What drove operating margin change for 3M?",
            gold_answer="Operating Margin for 3M in FY2022 decreased by 1.7% due to one-off charges.",
            gold_numeric=None,
        ),
    ]
    results = [
        RAGResult(sample_id="num1", mode="vg_rag", question="CapEx?", final_answer="1577", final_numeric=1577.0),
        RAGResult(sample_id="prose1", mode="vg_rag", question="Margin?", final_answer="SG&A increased"),
    ]
    summary = summarize_results(samples, results)
    assert summary["numeric_evaluable"] == 1
    assert summary["numeric_accuracy"] == pytest.approx(1.0)


def test_generate_json_recovers_truncated_json_without_raw_dump() -> None:
    from types import SimpleNamespace

    from vg_rag.config import LLMConfig
    from vg_rag.llm import OpenAICompatibleLLMClient

    cfg = LLMConfig(provider="ollama", model="qwen3:4b")
    client = OpenAICompatibleLLMClient(cfg)
    truncated = (
        '{\n  "answer_text": "8.74 billion USD",\n  "numeric_answer": 8.74,\n'
        '  "unit": "billions",\n  "currency": "USD",\n'
        '  "facts": [{"label": "Net PP&E", "value": 8738, "chunk_id": "c_3m_2018"}'
    )
    client._client.chat.completions.create = lambda **kwargs: SimpleNamespace(  # type: ignore[method-assign]
        choices=[SimpleNamespace(message=SimpleNamespace(content=truncated))]
    )
    parsed = client.generate_json("Return JSON")
    assert parsed["answer_text"] == "8.74 billion USD"
    assert parsed["numeric_answer"] == pytest.approx(8.74)
    assert parsed["unit"] == "billions"
    assert parsed["currency"] == "USD"
    assert parsed["cited_chunk_ids"] == ["c_3m_2018"]
    assert not parsed["answer_text"].startswith("{")


def test_openai_client_retries_on_rate_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import httpx
    import openai

    import vg_rag.llm.client as client_mod
    from vg_rag.config import LLMConfig

    sleeps: list[float] = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda sec: sleeps.append(sec))

    cfg = LLMConfig(provider="ollama", model="qwen3:4b", disable_thinking=False)
    client = client_mod.OpenAICompatibleLLMClient(cfg)
    attempts = 0

    def _rate_limited(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            req = httpx.Request("POST", "https://example.com/v1/chat/completions")
            resp = httpx.Response(429, request=req)
            raise openai.RateLimitError("rate limit", response=resp, body=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer_text": "ok"}'))]
        )

    client._client.chat.completions.create = _rate_limited  # type: ignore[method-assign]
    assert client.generate_json("Hi") == {"answer_text": "ok"}
    assert attempts == 2
    assert sleeps == [2.0]


@pytest.mark.parametrize("ending", [b"\n", b"", b'\n{"sample_id":"s2"'])
def test_run_evaluation_incremental_save_and_resume(tmp_path: Any, ending: bytes) -> None:
    from vg_rag.eval import load_results_jsonl, run_evaluation
    from vg_rag.schemas import RAGResult

    samples = [
        EvalSample(sample_id="s1", dataset="financebench", question="Q1?", gold_answer="10", gold_numeric=10.0),
        EvalSample(sample_id="s2", dataset="financebench", question="Q2?", gold_answer="20", gold_numeric=20.0),
    ]
    called_ids: list[str] = []

    class _FakePipe:
        def run(self, question: str, sample_id: str = "", **kwargs: Any) -> RAGResult:
            called_ids.append(sample_id)
            num = 10.0 if sample_id == "s1" else 20.0
            return RAGResult(sample_id=sample_id, mode="baseline", question=question, final_answer=str(num), final_numeric=num)

    # First run saves both; simulate partial checkpoint containing only s1
    run_dir = tmp_path / "runs"
    run_dir.mkdir(parents=True)
    seed_res = RAGResult(sample_id="s1", mode="baseline", question="Q1?", final_answer="10", final_numeric=10.0)
    (run_dir / "ckpt.jsonl").write_bytes(seed_res.model_dump_json().encode() + ending)

    results, summary = run_evaluation(
        pipeline=_FakePipe(),
        samples=samples,
        run_name="ckpt",
        outputs_dir=tmp_path,
        show_progress=False,
        resume=True,
    )
    assert called_ids == ["s2"]
    assert [r.sample_id for r in results] == ["s1", "s2"]
    assert summary["total_samples"] == 2
    assert summary["numeric_accuracy"] == pytest.approx(1.0)
    reloaded = load_results_jsonl(run_dir / "ckpt.jsonl")
    assert [r.sample_id for r in reloaded] == ["s1", "s2"]




