"""Offline tests for the closed-book and oracle baselines and the Cov/Acc/SelAcc summary."""

from __future__ import annotations

from typing import Any

import pytest

from vg_rag.config import VerifierRulesConfig
from vg_rag.eval.selective import (
    format_outcome_line,
    format_outcome_matrix,
    is_answered,
    outcome,
    selective_summary,
)
from vg_rag.eval.trace_view import end_text, last_phi, question_line, step_lines, step_marks
from vg_rag.pipeline import VerifierGuidedRAGPipeline
from vg_rag.pipeline.extra_baselines import (
    ClosedBookPipeline,
    OracleRetrievalPipeline,
    gold_chunks_by_sample,
)
from vg_rag.schemas import (
    ChunkMetadata,
    DocumentChunk,
    EvalSample,
    RAGResult,
    RetrievalFilter,
    RetrievedChunk,
    StepTrace,
)
from vg_rag.verifier import RuleBasedVerifier


class _RecordingLLM:
    """Returns one fixed JSON answer and keeps the prompts it was given."""

    def __init__(self, response: dict[str, Any]) -> None:
        self._response = response
        self.prompts: list[tuple[str, str | None]] = []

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
        self.prompts.append((user_prompt, system_prompt))
        return self._response


class _FixedRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.calls = 0

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        self.calls += 1
        return self._chunks


_GOLD = DocumentChunk(
    chunk_id="gold_1",
    text="FY2018 capital expenditures (purchases of property, plant and equipment): 1,577 million USD.",
    metadata=ChunkMetadata(company="Acme", year=2018, unit="millions", currency="USD"),
)

_GROUNDED = {
    "answer_text": "1,577 million USD in FY2018",
    "numeric_answer": 1577,
    "unit": "millions",
    "currency": "USD",
    "facts": [
        {"label": "CapEx", "value": 1577, "unit": "millions", "currency": "USD", "chunk_id": "gold_1"}
    ],
    "cited_chunk_ids": ["gold_1"],
}

_UNGROUNDED = {
    "answer_text": "2,023 million USD in FY2018",
    "numeric_answer": 2023,
    "unit": "millions",
    "currency": "USD",
    "facts": [
        {"label": "CapEx", "value": 2023, "unit": "millions", "currency": "USD", "chunk_id": "gold_1"}
    ],
    "cited_chunk_ids": ["gold_1"],
}

_QUESTION = "What was the FY2018 capital expenditure of Acme in USD millions?"


def _verifier() -> RuleBasedVerifier:
    return RuleBasedVerifier(VerifierRulesConfig())


def test_closed_book_calls_llm_once_without_evidence() -> None:
    llm = _RecordingLLM({"answer_text": "1,577 million USD", "numeric_answer": 1577, "unit": "millions"})
    res = ClosedBookPipeline(llm=llm).run(_QUESTION, sample_id="s1")

    assert res.mode == "closed_book"
    assert res.final_numeric == pytest.approx(1577.0)
    assert res.retrieved_chunk_ids == []
    assert res.cited_chunk_ids == []
    assert res.verified is False
    assert len(llm.prompts) == 1
    user_prompt, _ = llm.prompts[0]
    assert _QUESTION in user_prompt
    assert "Evidence" not in user_prompt


def test_gold_chunks_by_sample_skips_unknown_ids() -> None:
    sample = EvalSample(
        sample_id="s1",
        dataset="financebench",
        question=_QUESTION,
        gold_answer="1577",
        gold_evidence_ids=["gold_1", "not_in_corpus"],
    )
    assert gold_chunks_by_sample([sample], [_GOLD]) == {"s1": [_GOLD]}


def test_oracle_hands_gold_evidence_to_llm_and_verifies() -> None:
    llm = _RecordingLLM(_GROUNDED)
    pipeline = OracleRetrievalPipeline(llm=llm, verifier=_verifier(), gold_chunks={"s1": [_GOLD]})
    res = pipeline.run(_QUESTION, sample_id="s1", known_company="Acme")

    assert res.mode == "oracle"
    assert res.retrieved_chunk_ids == ["gold_1"]
    assert res.verified is True
    assert res.final_numeric == pytest.approx(1577.0)
    assert len(llm.prompts) == 1
    assert "1,577 million USD" in llm.prompts[0][0]


def test_oracle_is_not_verified_when_number_is_not_in_gold_evidence() -> None:
    pipeline = OracleRetrievalPipeline(
        llm=_RecordingLLM(_UNGROUNDED), verifier=_verifier(), gold_chunks={"s1": [_GOLD]}
    )
    res = pipeline.run(_QUESTION, sample_id="s1", known_company="Acme")

    assert res.verified is False
    assert res.steps[0].verification is not None
    assert "R3" in {v.rule_id for v in res.steps[0].verification.violations}


def test_oracle_without_gold_evidence_is_never_verified() -> None:
    llm = _RecordingLLM({"answer_text": "1,577 million USD", "numeric_answer": 1577})
    pipeline = OracleRetrievalPipeline(llm=llm, verifier=_verifier(), gold_chunks={})
    res = pipeline.run(_QUESTION, sample_id="unknown")

    assert res.retrieved_chunk_ids == []
    assert res.verified is False


def test_single_pass_verified_is_the_vg_rag_loop_stopped_after_one_step() -> None:
    retriever = _FixedRetriever([RetrievedChunk(chunk=_GOLD, score=0.9)])
    llm = _RecordingLLM(_UNGROUNDED)
    pipeline = VerifierGuidedRAGPipeline(
        retriever=retriever, llm=llm, verifier=_verifier(), max_steps=1  # type: ignore[arg-type]
    )
    res = pipeline.run(_QUESTION, sample_id="s1", known_company="Acme")

    assert retriever.calls == 1
    assert len(llm.prompts) == 1
    assert res.num_steps == 1
    assert res.verified is False


def _result(sample_id: str, mode: str, numeric: float | None, verified: bool) -> RAGResult:
    return RAGResult(
        sample_id=sample_id,
        mode=mode,
        question="q",
        final_answer="" if numeric is None else str(numeric),
        final_numeric=numeric,
        verified=verified,
    )


def _samples() -> list[EvalSample]:
    numeric = [
        EvalSample(sample_id=f"n{i}", dataset="financebench", question="q", gold_answer="100", gold_numeric=100.0)
        for i in range(1, 5)
    ]
    prose = EvalSample(
        sample_id="p1",
        dataset="financebench",
        question="q",
        gold_answer="The company relies on debt financing.",
    )
    return [*numeric, prose]


def test_selective_summary_counts_unverified_runs_as_refusals() -> None:
    results = [
        _result("n1", "vg_rag", 100.0, verified=True),  # answered, correct
        _result("n2", "vg_rag", 250.0, verified=True),  # answered, wrong
        _result("n3", "vg_rag", 100.0, verified=False),  # right number, but refused
        _result("n4", "vg_rag", 7.0, verified=False),  # refused
        _result("p1", "vg_rag", None, verified=True),  # prose gold answer: not counted
    ]
    summary = selective_summary(_samples(), results)

    assert summary["numeric_questions"] == 4
    assert summary["answered"] == 2
    assert summary["correct"] == 1
    assert summary["coverage"] == pytest.approx(0.5)
    assert summary["accuracy"] == pytest.approx(0.25)
    assert summary["selective_accuracy"] == pytest.approx(0.5)


def test_selective_summary_treats_methods_without_final_check_as_always_answering() -> None:
    results = [
        _result("n1", "baseline", 100.0, verified=False),
        _result("n2", "baseline", 250.0, verified=False),
        _result("n3", "baseline", 100.0, verified=False),
        _result("n4", "baseline", None, verified=False),
    ]
    summary = selective_summary(_samples(), results)

    assert is_answered(results[0]) is True
    assert summary["answered"] == 4
    assert summary["correct"] == 2
    assert summary["coverage"] == pytest.approx(1.0)
    assert summary["accuracy"] == pytest.approx(0.5)
    assert summary["selective_accuracy"] == pytest.approx(0.5)


def test_selective_summary_with_no_numeric_question_reports_none() -> None:
    summary = selective_summary(_samples()[-1:], [_result("p1", "oracle", None, verified=True)])

    assert summary["numeric_questions"] == 0
    assert summary["coverage"] is None
    assert summary["accuracy"] is None
    assert summary["selective_accuracy"] is None


def test_outcome_matrix_shows_each_question_under_each_run() -> None:
    checked = [
        _result("n1", "vg_rag", 100.0, verified=True),  # answered, correct
        _result("n2", "vg_rag", 250.0, verified=True),  # answered, wrong
        _result("n3", "vg_rag", 100.0, verified=False),  # right number, but refused
        _result("p1", "vg_rag", None, verified=True),  # prose gold answer: no row
    ]
    unchecked = [_result("n1", "baseline", 100.0, verified=False)]

    assert outcome(_samples()[0], checked[0]) == "correct"
    assert outcome(_samples()[2], checked[2]) == "refused"
    assert outcome(_samples()[-1], checked[3]) is None

    # One line per run: the four numeric questions in file order (n4 is in neither run),
    # the prose question skipped.
    assert format_outcome_line(_samples(), checked) == "C W R -"
    assert format_outcome_line(_samples(), unchecked) == "C - - -"

    lines = format_outcome_matrix(_samples(), [("a", checked), ("b", unchecked)]).splitlines()

    assert lines[0] == "| Question | Gold | a | b |"
    assert lines[2:] == [
        "| n1 | 100 | C | C |",
        "| n2 | 100 | W | - |",
        "| n3 | 100 | R | - |",
    ]


def test_trace_view_puts_one_question_on_one_line() -> None:
    logged = [
        "SLOTS s1=capex|MMM|FY2018|consolidated; answer=s1",
        'SEARCH "3M capital expenditures 2018" -> P1, P2 | phi 0.00 -> 0.00 | candidate 1 of 3',
        "PROPOSE s1 = 1577 million (P2) -> failed quote | phi 0.00 -> 0.83",
        "this is not an action",
        "PROPOSE s1 = 1577 million (P2) -> passed all checks | phi 0.83 -> 1.00 | candidate 2 of 3",
        "ANSWER",
        "answered",
    ]
    steps = [StepTrace(step=i, query="", action_taken=line) for i, line in enumerate(logged)]
    answered = _result("n1", "vg_rag", 100.0, verified=True).model_copy(
        update={"steps": steps, "num_steps": 13}
    )

    assert step_marks(answered) == "S P- ? P+ A"
    assert last_phi(answered) == 1.0
    assert end_text(answered) == "answered"
    assert question_line(_samples()[0], answered) == (
        "n1 C | gold 100 | ans 100.0 | calls 13 | phi 1.00 | S P- ? P+ A"
    )
    unchecked = answered.model_copy(
        update={"steps": [StepTrace(step=1, query="", action_taken="PROPOSE s1 = 5 (P1) -> recorded")]}
    )
    assert step_marks(unchecked) == "P"
    assert step_lines(answered, limit=12)[1] == '1. SEARCH "3M c'

    refused_steps = [
        StepTrace(step=1, query="", action_taken="PASS 1 | no claim was written | phi 0.00"),
        StepTrace(step=2, query="final check", action_taken="refused (budget): s1: no claim passed"),
    ]
    refused = _result("n3", "retry", 100.0, verified=False).model_copy(
        update={"steps": refused_steps, "num_steps": 18}
    )

    assert step_marks(refused) == "T"
    assert last_phi(refused) == 0.0
    assert question_line(_samples()[2], refused).endswith(
        "| calls 18 | phi 0.00 | T | refused (budget): s1: no claim passed"
    )
