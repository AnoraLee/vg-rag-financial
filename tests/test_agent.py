"""Tests for the agent: time-locked environment, slots, the ReAct loop and the vote.

They use the proposal's made-up company ABC and a scripted LLM, so no model is called.
d1: consolidated report 2023 (published 10/03/2024): 680 for 2023, 500 for 2022.
d2: parent-company report 2023 (published 10/03/2024): 420 and 310.
d3: a correction published 20/04/2024 that changes the 2023 figure to 650.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from vg_rag.agent import (
    AgentConfig,
    InMemoryEnvironment,
    MultiRolloutVotingPipeline,
    ReActPipeline,
    RetrieverEnvironment,
    decompose,
    evaluate_formula,
    page_from_chunk,
    parse_decomposition,
    vote,
)
from vg_rag.agent.react import REFUSED_TEXT
from vg_rag.schemas import ChunkMetadata, DocumentChunk, RetrievedChunk
from vg_rag.verifier.claim_checks import SourcePage

TAU = date(2024, 3, 15)
TABLE = "Đơn vị tính: tỷ đồng\nChỉ tiêu Năm 2023 Năm 2022\nLợi nhuận sau thuế {a} {b}\n"

D1 = SourcePage(
    doc_id="d1",
    page=12,
    text=TABLE.format(a=680, b=500),
    ticker="ABC",
    period="2023",
    scope="hợp nhất",
    published_on=date(2024, 3, 10),
    source_id="chunk-d1",
)
D2 = D1.model_copy(
    update={
        "doc_id": "d2",
        "page": 9,
        "text": TABLE.format(a=420, b=310),
        "scope": "công ty mẹ",
        "source_id": "chunk-d2",
    }
)
D3 = D1.model_copy(
    update={
        "doc_id": "d3",
        "page": 1,
        "text": "Đính chính: lợi nhuận sau thuế hợp nhất năm 2023 là 650 tỷ đồng.",
        "published_on": date(2024, 4, 20),
        "source_id": "chunk-d3",
    }
)
PAGES = [D1, D2, D3]

S1 = {"id": "s1", "metric": "lợi nhuận sau thuế", "ticker": "abc", "period": "2023", "unit": "tỷ đồng"}
S2 = {"id": "s2", "metric": "lợi nhuận sau thuế", "ticker": "ABC", "period": "2022", "unit": "tỷ đồng"}
S3 = {"id": "s3", "formula": "(s1 - s2) / abs(s2) * 100", "unit": "%"}
SLOTS_ONE = {"slots": [S1], "answer": "s1"}
SLOTS_GROWTH = {"slots": [S1, S2, S3], "answer": "s3"}

SEARCH = {"action": "SEARCH", "query": "lợi nhuận sau thuế 2023"}
QUOTE_D1 = "Lợi nhuận sau thuế 680 500"


def propose(slot: str, value: float, page: str, quote: str = QUOTE_D1) -> dict[str, Any]:
    return {"action": "PROPOSE", "slot": slot, "value": value, "unit": "tỷ", "quote": quote, "page": page}


class ScriptedLLM:
    """Replies with a fixed list of JSON objects, then keeps searching."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.temperatures: list[float | None] = []

    def generate(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError

    def generate_json(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.prompts.append(user_prompt)
        self.temperatures.append(temperature)
        return self.replies.pop(0) if self.replies else dict(SEARCH)


def react(replies: list[dict[str, Any]], max_steps: int = 8) -> tuple[ReActPipeline, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    pipeline = ReActPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment(PAGES, tau=tau),
        config=AgentConfig(max_steps=max_steps),
    )
    return pipeline, llm


# --- environment -------------------------------------------------------------------------


def test_time_lock_hides_documents_published_after_the_question_date() -> None:
    on_the_day = InMemoryEnvironment(PAGES, tau=TAU)
    assert {page.doc_id for page in on_the_day.search("lợi nhuận sau thuế")} == {"d1", "d2"}
    assert on_the_day.open("d3", 1) is None
    assert on_the_day.open("d1", 12) is D1

    before_publication = InMemoryEnvironment(PAGES, tau=date(2024, 3, 9))
    assert before_publication.search("lợi nhuận sau thuế") == []
    assert before_publication.tickers() == []

    no_cutoff = InMemoryEnvironment(PAGES, tau=None)
    assert {page.doc_id for page in no_cutoff.search("lợi nhuận sau thuế")} == {"d1", "d2", "d3"}


def test_a_document_without_publication_date_is_locked_out() -> None:
    undated = D1.model_copy(update={"published_on": None})
    assert InMemoryEnvironment([undated], tau=TAU).search("lợi nhuận") == []
    assert len(InMemoryEnvironment([undated], tau=None).search("lợi nhuận")) == 1


def test_search_filters_narrow_the_result() -> None:
    env = InMemoryEnvironment(PAGES, tau=TAU)
    assert [page.doc_id for page in env.search("lợi nhuận", scope="công ty mẹ")] == ["d2"]
    assert [page.doc_id for page in env.search("lợi nhuận", scope="consolidated")] == ["d1"]
    assert env.search("lợi nhuận", ticker="XYZ") == []
    assert env.search("lợi nhuận", period="2021") == []


class _FakeRetriever:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, Any]] = []

    def retrieve(self, query: str, top_k: int | None = None, retrieval_filter: Any = None):
        self.calls.append({"query": query, "top_k": top_k, "filter": retrieval_filter})
        return [RetrievedChunk(chunk=chunk, score=1.0) for chunk in self.chunks[:top_k]]


def _chunk(chunk_id: str, doc_id: str, page: int | None = None, scope: str | None = None) -> DocumentChunk:
    meta = ChunkMetadata(doc_id=doc_id, company="3M", year=2018, period="FY2018", page=page, scope=scope)
    return DocumentChunk(chunk_id=chunk_id, text="Capital expenditures 1,577", metadata=meta)


def test_a_chunk_becomes_a_page_with_one_document_page_pair() -> None:
    without_page = page_from_chunk(_chunk("docA__c0001", "docA"), default_scope="consolidated")
    assert (without_page.doc_id, without_page.page) == ("docA__c0001", 1)
    assert without_page.source_id == "docA__c0001"
    assert (without_page.ticker, without_page.period, without_page.scope) == ("3M", "FY2018", "consolidated")

    with_page = page_from_chunk(_chunk("docA__c0007", "docA", page=47, scope="separate"))
    assert (with_page.doc_id, with_page.page, with_page.scope) == ("docA", 47, "separate")


def test_retriever_environment_applies_the_time_lock_and_reopens_seen_pages() -> None:
    retriever = _FakeRetriever([_chunk("old__c0", "old"), _chunk("new__c0", "new"), _chunk("undated__c0", "x")])
    published = {"old": date(2019, 2, 7), "new": date(2024, 6, 1)}
    env = RetrieverEnvironment(retriever, ["3M"], tau=TAU, top_k=2, published=published)

    pages = env.search("capital expenditures", ticker="3M", period="FY2018")

    assert [page.source_id for page in pages] == ["old__c0"]
    assert retriever.calls[0]["top_k"] == 6  # fetches more, then drops the locked pages
    assert retriever.calls[0]["filter"].company == "3M"
    assert retriever.calls[0]["filter"].year == 2018
    assert env.open("old__c0", 1) is not None
    assert env.open("new__c0", 1) is None
    assert env.tickers() == ["3M"]

    unlocked = RetrieverEnvironment(retriever, ["3M"], tau=None, top_k=2)
    assert len(unlocked.search("capital expenditures")) == 2
    assert retriever.calls[-1]["filter"] is None


# --- slots -------------------------------------------------------------------------------


def test_slots_get_the_catalogue_spelling_and_default_scope() -> None:
    decomposition, problems = parse_decomposition(SLOTS_GROWTH, ["ABC", "XYZ"])

    assert problems == []
    assert decomposition is not None
    slots = decomposition.by_id()
    assert slots["s1"].ticker == "ABC"
    assert slots["s1"].scope == "consolidated"
    assert slots["s3"].operands == ["s1", "s2"]
    assert decomposition.answer_slot == "s3"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"slots": []}, "non-empty list"),
        ({"slots": [{**S1, "ticker": "QQQ"}]}, "not in the list of companies"),
        ({"slots": [{**S1, "period": "last year"}]}, "has no year"),
        ({"slots": [{**S1, "scope": "group"}]}, "scope must be"),
        ({"slots": [S1, {"id": "s2", "formula": "s1 / s9"}]}, "undeclared ids"),
        ({"slots": [S1, {"id": "s2", "formula": "s1 / s2"}]}, "refers back to itself"),
        ({"slots": [S1, {"id": "s2", "formula": "s1 +* 2"}]}, "cannot be evaluated"),
        ({"slots": [S1], "answer": "s7"}, "not a declared slot id"),
        ({"slots": [S1, S1]}, "repeated"),
    ],
)
def test_bad_slot_output_is_rejected_by_the_program(payload: dict[str, Any], expected: str) -> None:
    decomposition, problems = parse_decomposition(payload, ["ABC"])

    assert decomposition is None
    assert any(expected in problem for problem in problems), problems


def test_decompose_retries_once_and_then_gives_up() -> None:
    bad = {"slots": [{**S1, "ticker": "QQQ"}]}

    llm = ScriptedLLM([bad, SLOTS_ONE])
    decomposition, calls = decompose(llm, "câu hỏi", ["ABC"])
    assert decomposition is not None and calls == 2
    assert "previous output was rejected" in llm.prompts[1]
    assert "ABC" in llm.prompts[0]

    decomposition, calls = decompose(ScriptedLLM([bad, bad]), "câu hỏi", ["ABC"])
    assert decomposition is None and calls == 2


def test_formula_is_computed_by_the_program() -> None:
    assert evaluate_formula("(s1 - s2) / abs(s2) * 100", {"s1": 680e9, "s2": 500e9}) == pytest.approx(36.0)
    assert evaluate_formula("s1 / s2", {"s1": 1.0, "s2": 0.0}) is None
    assert evaluate_formula("__import__('os')", {}) is None


# --- ReAct -------------------------------------------------------------------------------


def test_react_answers_when_every_slot_has_a_passing_claim() -> None:
    pipeline, llm = react(
        [
            SLOTS_GROWTH,
            SEARCH,
            {"action": "OPEN", "page": "P1"},
            propose("s1", 680, "P1"),
            propose("s2", 500, "P1"),
            {"action": "CALC", "slot": "s3"},
            {"action": "ANSWER"},
        ]
    )

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC tăng bao nhiêu phần trăm?", "q1", tau=TAU)

    assert result.mode == "react"
    assert result.verified is True
    assert result.final_numeric == pytest.approx(36.0)
    assert result.final_unit == "%"
    assert result.num_steps == 7  # 1 slot call + 6 action steps
    assert result.cited_chunk_ids == ["chunk-d1"]
    assert result.retrieved_chunk_ids == ["chunk-d1", "chunk-d2"]
    assert result.steps[0].action_taken.startswith("SLOTS s1=lợi nhuận sau thuế|ABC|2023|consolidated;")
    assert result.steps[0].action_taken.endswith("answer=s3")
    assert [step.action_taken for step in result.steps][5:] == ["CALC s3 = 36", "ANSWER", "answered"]
    assert "Question date: 2024-03-15" in llm.prompts[1]
    assert "(nothing yet: start with a SEARCH)" in llm.prompts[1]
    assert "s1 (lookup): lợi nhuận sau thuế | ABC | 2023 | consolidated" in llm.prompts[1]
    assert "recorded: 680 tỷ" in llm.prompts[4]


def test_react_is_not_told_the_verdict_and_is_refused_at_the_final_check() -> None:
    # The agent reads the parent-company report (P2) for a consolidated slot.
    pipeline, llm = react(
        [SLOTS_ONE, SEARCH, propose("s1", 420, "P2", "Lợi nhuận sau thuế 420 310"), {"action": "ANSWER"}]
    )

    result = pipeline.run("Lợi nhuận sau thuế hợp nhất 2023 của ABC?", "q2", tau=TAU)

    assert result.verified is False
    assert result.final_numeric is None
    assert result.final_answer == REFUSED_TEXT
    assert result.cited_chunk_ids == []
    assert result.steps[-1].action_taken == "refused: s1: failed scope"
    assert "-> recorded" in llm.prompts[3] and "scope" not in llm.prompts[3].split("Steps so far:")[1].split("On screen:")[0]


def test_react_before_the_publication_date_finds_nothing_and_refuses() -> None:
    pipeline, _ = react([SLOTS_ONE, SEARCH, {"action": "REFUSE", "reason": "no report yet"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q3", tau=date(2024, 3, 9))

    assert result.verified is False
    assert result.retrieved_chunk_ids == []
    assert result.steps[1].action_taken.endswith("-> no pages")
    assert result.steps[-1].action_taken.startswith("refused: the agent refused: no report yet")


def test_react_cannot_cite_the_later_correction() -> None:
    # Asked on 15/03 the corpus has no d3, so 650 can only be proposed against a page that says 680.
    pipeline, _ = react([SLOTS_ONE, SEARCH, propose("s1", 650, "P1"), {"action": "ANSWER"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4", tau=TAU)

    assert result.verified is False
    assert result.steps[-1].action_taken == "refused: s1: failed num"


def test_a_bare_number_is_accepted_as_a_page_ref() -> None:
    pipeline, _ = react([SLOTS_ONE, SEARCH, {"action": "OPEN", "page": 1}, propose("s1", 680, "1")])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4b", tau=TAU)

    assert result.steps[2].action_taken == "OPEN P1"
    assert result.steps[3].action_taken == "PROPOSE s1 = 680 tỷ (P1) -> recorded"


def test_react_stops_at_the_step_budget() -> None:
    pipeline, llm = react([SLOTS_ONE], max_steps=4)

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q5", tau=TAU)

    assert result.num_steps == 5  # 1 slot call + 4 action steps
    assert result.verified is False
    assert result.steps[-1].action_taken == "refused: s1: no claim was proposed"
    assert "This is the last step" in llm.prompts[-1]
    assert "This is the last step" not in llm.prompts[-2]


def test_react_answers_at_the_budget_if_the_slots_are_covered() -> None:
    pipeline, _ = react([SLOTS_ONE, SEARCH, propose("s1", 680, "P1")], max_steps=2)

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q6", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)


def test_invalid_actions_are_ignored_but_still_cost_a_step() -> None:
    pipeline, _ = react(
        [
            SLOTS_ONE,
            {"action": "DANCE"},
            {"action": "OPEN", "page": "P9"},
            {"action": "PROPOSE", "slot": "s1", "value": 680, "page": "P9"},
            {"action": "PROPOSE", "slot": "s8", "value": 680, "page": "P1"},
            {"action": "CALC", "slot": "s1"},
            SEARCH,
            {"action": "PROPOSE", "slot": "s1", "value": "nhiều", "page": "P1"},
            {"action": "ANSWER"},
        ]
    )

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q7", tau=TAU)

    actions = [step.action_taken for step in result.steps][1:]  # step 0 is the slots
    assert actions[0] == "invalid action 'DANCE': ignored"
    assert actions[1] == "OPEN 'P9': no such page"
    assert "unknown page ref" in actions[2]
    assert "not a lookup slot" in actions[3]
    assert "not a derived slot" in actions[4]
    assert "is not a number" in actions[6]
    assert result.num_steps == 9
    assert result.verified is False


def test_react_refuses_a_question_it_cannot_turn_into_slots() -> None:
    pipeline, _ = react([{"slots": []}, {"oops": 1}])

    result = pipeline.run("???", "q8", tau=TAU)

    assert result.verified is False
    assert result.num_steps == 2
    assert result.steps[0].action_taken == "refused: question not understood"


@pytest.mark.parametrize(
    ("wanted_unit", "value", "unit"),
    [("triệu đồng", 680000.0, "triệu đồng"), (None, 680.0, "tỷ")],
)
def test_answer_is_given_in_the_unit_the_question_wants(
    wanted_unit: str | None, value: float, unit: str
) -> None:
    slots = {"slots": [{**S1, "unit": wanted_unit}], "answer": "s1"}
    pipeline, _ = react([slots, SEARCH, propose("s1", 680, "P1"), {"action": "ANSWER"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q9", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(value)
    assert result.final_unit == unit


# --- voting ------------------------------------------------------------------------------


def test_vote_counts_equal_values_together_and_breaks_ties_by_order() -> None:
    assert vote([680.0, 650.0, 680.0]) == (0, 2)
    assert vote([650.0, 680.0]) == (0, 1)
    assert vote([650.0, 680.0, 680.0]) == (1, 2)
    assert vote([100.0, 101.0]) == (0, 2)  # within the scorer's tolerance: the same answer


def test_voting_takes_the_value_most_rollouts_agree_on() -> None:
    pipeline, llm = react(
        [
            SLOTS_ONE,
            SEARCH, propose("s1", 680, "P1"), {"action": "ANSWER"},
            SEARCH, {"action": "REFUSE", "reason": "unsure"},
            SEARCH, propose("s1", 680, "P1"), {"action": "ANSWER"},
        ],
        max_steps=4,
    )  # fmt: skip
    voting = MultiRolloutVotingPipeline(pipeline, rollouts=3, temperature=0.7)

    result = voting.run("Lợi nhuận sau thuế 2023 của ABC?", "q10", tau=TAU)

    assert result.mode == "voting"
    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)
    assert result.num_steps == 9  # 1 slot call + 3 + 2 + 3 action steps
    assert llm.temperatures == [None] + [0.7] * 8
    assert result.steps[-1].action_taken == "VOTE: 2 of 3 rollouts answered; 680 wins with 2 vote(s)"


def test_voting_refuses_when_no_rollout_answers() -> None:
    pipeline, _ = react(
        [SLOTS_ONE, {"action": "REFUSE", "reason": "a"}, {"action": "REFUSE", "reason": "b"}],
        max_steps=3,
    )
    voting = MultiRolloutVotingPipeline(pipeline, rollouts=2)

    result = voting.run("Lợi nhuận sau thuế 2023 của ABC?", "q11", tau=TAU)

    assert result.verified is False
    assert result.final_numeric is None
    assert result.steps[-1].action_taken == "VOTE: 0 of 2 rollouts answered -> refuse"
