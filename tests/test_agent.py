"""Tests for the agent: time-locked environment, slots, ReAct, the vote, VG-RAG, Self-Eval,
and the two turn-level baselines (single pass and Retry-on-Reject).

They use the proposal's made-up company ABC and a scripted LLM, so no model is called.
d1: consolidated report 2023 (published 10/03/2024): 680 for 2023, 500 for 2022.
d2: parent-company report 2023 (published 10/03/2024): 420 and 310.
d3: a correction published 20/04/2024 that changes the 2023 figure to 650.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest

from vg_rag.agent import (
    AgentConfig,
    InMemoryEnvironment,
    LLMJudge,
    MultiRolloutVotingPipeline,
    ReActPipeline,
    RetrieverEnvironment,
    RetryOnRejectPipeline,
    SelfEvalSearchPipeline,
    SinglePassPipeline,
    VerifierGuidedPipeline,
    decompose,
    evaluate_formula,
    page_from_chunk,
    parse_decomposition,
    retry_config,
    vg_rag_config,
    vote,
)
from vg_rag.agent.guided import vg_rag_adaptive_config
from vg_rag.agent.loop import action_name, adaptive_step_width, slots_trace
from vg_rag.agent.react import REFUSED_TEXT
from vg_rag.agent.self_eval import verdict_from_reply
from vg_rag.agent.slots import EXAMPLES, build_decompose_prompt
from vg_rag.agent.turns import reply_shape
from vg_rag.cli import build_preset_command, find_repo_root, load_cli_settings
from vg_rag.eval.naming import build_run_name
from vg_rag.eval.trace_view import last_phi, step_marks
from vg_rag.schemas import ChunkMetadata, DocumentChunk, RetrievedChunk
from vg_rag.verifier.claim_checks import Claim, ClaimVerdict, Slot, SourcePage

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


class _StrictRetriever(_FakeRetriever):
    """Returns only the chunks that match every filter, as the vector store does.

    With `fallback` it behaves as the repo's retriever is configured: when nothing matches,
    it searches again with no filter at all, so chunks of other companies come back.
    """

    def __init__(self, chunks: list[DocumentChunk], fallback: bool = False) -> None:
        super().__init__(chunks)
        self.fallback = fallback

    def retrieve(self, query: str, top_k: int | None = None, retrieval_filter: Any = None):
        self.calls.append({"query": query, "top_k": top_k, "filter": retrieval_filter})
        wanted = retrieval_filter
        matching = [
            chunk
            for chunk in self.chunks
            if wanted is None
            or (
                (not wanted.company or chunk.metadata.company == wanted.company)
                and (not wanted.year or chunk.metadata.year == wanted.year)
                and (not wanted.scope or chunk.metadata.scope == wanted.scope)
            )
        ]
        found = matching or (self.chunks if self.fallback else [])
        return [RetrievedChunk(chunk=chunk, score=1.0) for chunk in found[:top_k]]


def _other_company(chunk_id: str) -> DocumentChunk:
    meta = ChunkMetadata(doc_id=chunk_id, company="Other Co", year=2018, period="FY2018")
    return DocumentChunk(chunk_id=chunk_id, text="Capital expenditures 9,999", metadata=meta)


def _filters(retriever: _FakeRetriever) -> list[tuple[Any, Any, Any]]:
    return [
        (call["filter"].company, call["filter"].year, call["filter"].scope)
        for call in retriever.calls
    ]


def test_a_search_with_a_company_filter_never_shows_another_company() -> None:
    # The index stores no scope for these chunks, so the scope filter matches nothing and
    # the retriever falls back to an unfiltered search that ranks another company first.
    chunks = [_other_company("other__c0"), _chunk("mmm__c0", "mmm")]
    env = RetrieverEnvironment(_StrictRetriever(chunks, fallback=True), ["3M", "Other Co"])

    pages = env.search("capital expenditures", ticker="3M", period="2018", scope="consolidated")

    assert [page.source_id for page in pages] == ["mmm__c0"]
    assert env.open("other__c0", 1) is None  # never shown, so it cannot be opened either


def test_search_gives_up_the_scope_then_the_year_but_not_the_company() -> None:
    retriever = _StrictRetriever([_other_company("other__c0"), _chunk("mmm__c0", "mmm")])
    env = RetrieverEnvironment(retriever, ["3M", "Other Co"])

    pages = env.search("capital expenditures", ticker="3M", period="2019", scope="consolidated")

    assert [page.source_id for page in pages] == ["mmm__c0"]
    assert _filters(retriever) == [("3M", 2019, "consolidated"), ("3M", 2019, None), ("3M", None, None)]

    retriever.calls.clear()
    assert env.search("capital expenditures", ticker="Nobody Inc", period="2018") == []
    assert _filters(retriever) == [("Nobody Inc", 2018, None), ("Nobody Inc", None, None)]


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


def test_an_unknown_answer_id_is_never_replaced_by_the_program() -> None:
    # The model copies "s4" from a worked example into a list that ends at s3. Only one
    # figure of that list feeds no formula, but the program still does not pick it.
    decomposition, problems = parse_decomposition(
        {"slots": [S1, S2, S3], "answer": "s4"}, ["ABC"]
    )

    assert decomposition is None
    assert len(problems) == 1 and "not a declared slot id" in problems[0]

    # An id that is in the list is kept, also when it is not the last figure.
    kept, _ = parse_decomposition({"slots": [S1, S2, S3], "answer": "s1"}, ["ABC"])
    assert kept is not None and kept.answer_slot == "s1"


def test_the_message_for_an_unknown_answer_id_names_the_missing_formula() -> None:
    # Seen with qwen3:4b on a growth-rate question: two yearly figures and no formula.
    decomposition, problems = parse_decomposition({"slots": [S1, S2], "answer": "s4"}, ["ABC"])

    assert decomposition is None
    assert len(problems) == 1
    assert "your list only has s1, s2" in problems[0]
    # The message names the next free id for the missing formula.
    assert '{"id": "s3", "formula": "...", "unit": ...}' in problems[0]
    assert 'set "answer" to "s3"' in problems[0]


def test_the_slot_trace_ends_with_the_answer_id() -> None:
    growth, _ = parse_decomposition(SLOTS_GROWTH, ["ABC"])
    assert growth is not None
    assert slots_trace(growth).action_taken.endswith("answer=s3")


def test_every_worked_example_of_the_prompt_passes_the_program_check() -> None:
    shown = [json.loads(line) for line in EXAMPLES if line.startswith("{")]

    assert len(shown) == 3
    for payload in shown:
        decomposition, problems = parse_decomposition(payload, ["ABC"])
        assert problems == []
        assert decomposition is not None
    # The third example is a change between two years: two lookups and one formula.
    change, _ = parse_decomposition(shown[2], ["ABC"])
    assert change is not None
    assert [slot.is_derived for slot in change.slots] == [False, False, True]
    assert all(line in build_decompose_prompt("q", ["ABC"]) for line in EXAMPLES if line)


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
    assert result.steps[-1].action_taken == "refused (weak): s1: failed scope"
    assert "-> recorded" in llm.prompts[3] and "scope" not in llm.prompts[3].split("Steps so far:")[1].split("On screen:")[0]


def test_react_before_the_publication_date_finds_nothing_and_refuses() -> None:
    pipeline, _ = react([SLOTS_ONE, SEARCH, {"action": "REFUSE", "reason": "no report yet"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q3", tau=date(2024, 3, 9))

    assert result.verified is False
    assert result.retrieved_chunk_ids == []
    assert result.steps[1].action_taken.endswith("-> no pages")
    assert result.steps[-1].action_taken == (
        "refused (agent): no report yet; s1: no claim was proposed"
    )


def test_react_cannot_cite_the_later_correction() -> None:
    # Asked on 15/03 the corpus has no d3, so 650 can only be proposed against a page that says 680.
    pipeline, _ = react([SLOTS_ONE, SEARCH, propose("s1", 650, "P1"), {"action": "ANSWER"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4", tau=TAU)

    assert result.verified is False
    assert result.steps[-1].action_taken == "refused (weak): s1: failed num"


def test_a_bare_number_is_accepted_as_a_page_ref() -> None:
    pipeline, _ = react([SLOTS_ONE, SEARCH, {"action": "OPEN", "page": 1}, propose("s1", 680, "1")])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4b", tau=TAU)

    assert result.steps[2].action_taken == "OPEN P1"
    assert result.steps[3].action_taken == "PROPOSE s1 = 680 tỷ (P1) -> recorded"


NO_PAGE = 'PROPOSE s1: no page given, ignored. Add "page" with the ref of the page the quote is on'


def without_page(slot: str, value: float, quote: str = QUOTE_D1) -> dict[str, Any]:
    claim = propose(slot, value, "P1", quote)
    del claim["page"]
    return claim


def test_a_claim_without_a_page_is_read_on_the_page_that_is_open() -> None:
    pipeline, _ = react(
        [SLOTS_ONE, SEARCH, {"action": "OPEN", "page": "P1"}, without_page("s1", 680), {"action": "ANSWER"}]
    )

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4c", tau=TAU)

    assert result.steps[3].action_taken == "PROPOSE s1 = 680 tỷ (P1) -> recorded"
    assert result.verified is True
    assert result.cited_chunk_ids == ["chunk-d1"]


def test_a_claim_without_a_page_is_placed_by_its_quote_when_one_page_on_screen_holds_it() -> None:
    # After the search both P1 and P2 are on screen; only P1 prints "... 680 500".
    pipeline, _ = react([SLOTS_ONE, SEARCH, without_page("s1", 680)])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4d", tau=TAU)

    assert result.steps[2].action_taken == "PROPOSE s1 = 680 tỷ (P1) -> recorded"


def test_a_claim_without_a_page_is_not_guessed_when_the_page_is_in_doubt() -> None:
    on_both_pages = without_page("s1", 680, quote="Lợi nhuận sau thuế")
    pipeline, _ = react([SLOTS_ONE, without_page("s1", 680), SEARCH, on_both_pages])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4e", tau=TAU)

    assert result.steps[1].action_taken == NO_PAGE  # nothing on screen yet
    assert result.steps[3].action_taken == NO_PAGE  # two pages hold this quote
    assert result.verified is False


def test_a_claim_placed_on_the_open_page_still_goes_through_the_six_checks() -> None:
    # The open page is the parent-company report: the claim is placed there and fails scope.
    pipeline, _ = guided(
        [SLOTS_ONE, SEARCH, {"action": "OPEN", "page": "P2"}, without_page("s1", 420, QUOTE_D2)],
        max_steps=3,
        candidates=1,
    )

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "g4f", tau=TAU)

    assert result.steps[3].action_taken == "PROPOSE s1 = 420 tỷ (P2) -> failed scope | phi 0.00 -> 0.83"
    assert result.verified is False


REPEATED = (
    'SEARCH "lợi nhuận sau thuế 2023": already made, it returns the same pages. '
    "Not carried out: OPEN a page or PROPOSE instead"
)


def test_a_search_that_shows_no_new_page_says_so_in_the_history() -> None:
    other_words = {"action": "SEARCH", "query": "lợi nhuận sau thuế"}
    pipeline, llm = react([SLOTS_ONE, SEARCH, other_words, {"action": "REFUSE", "reason": "stop"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4g", tau=TAU)

    assert result.steps[1].action_taken == 'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2'
    assert result.steps[2].action_taken == 'SEARCH "lợi nhuận sau thuế" -> P1, P2 (no new page)'
    assert '2. SEARCH "lợi nhuận sau thuế" -> P1, P2 (no new page)' in llm.prompts[3]


def test_the_same_search_is_not_carried_out_twice() -> None:
    # Same words in another order and the period written another way: still the same search.
    again = {"action": "SEARCH", "query": "2023 thuế sau lợi nhuận", "period": "FY2023"}
    first = {"action": "SEARCH", "query": "lợi nhuận sau thuế 2023", "period": "2023"}
    pipeline, llm = react([SLOTS_ONE, first, again, {"action": "REFUSE", "reason": "stop"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4j", tau=TAU)

    assert result.steps[1].action_taken == 'SEARCH "lợi nhuận sau thuế 2023" [2023] -> P1, P2'
    assert result.steps[2].action_taken == (
        'SEARCH "2023 thuế sau lợi nhuận": already made, it returns the same pages. '
        "Not carried out: OPEN a page or PROPOSE instead"
    )
    assert "On screen:\n[P1" in llm.prompts[3]  # the pages of the first search are still shown


def test_a_repeated_search_does_not_beat_a_candidate_that_can_be_carried_out() -> None:
    # Before, a tie went to the first candidate even when it was the same search again.
    pipeline, _ = guided(
        [
            SLOTS_ONE,
            SEARCH, SEARCH, SEARCH,
            SEARCH, {"action": "OPEN", "page": "P1"}, SEARCH,
            SEARCH, SEARCH, SEARCH,
        ],
        max_steps=3,
    )  # fmt: skip

    result = pipeline.run(QUESTION, "g7", tau=TAU)

    assert [step.action_taken for step in result.steps][1:] == [
        'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2 | phi 0.00 -> 0.00 | candidate 1 of 3',
        "OPEN P1 | phi 0.00 -> 0.00 | candidate 2 of 3",
        f"{REPEATED} | phi 0.00 -> 0.00 | candidate 1 of 3",  # none can be carried out
        "refused (weak): s1: no claim was proposed",
    ]


def test_repeated_failed_claim_yields_to_open_and_corrected_quote() -> None:
    bad = propose("s1", 680, "P1", "$680")
    open_page = {"action": "OPEN", "page": "P1"}
    pipeline, llm = guided(
        [SLOTS_ONE, SEARCH, SEARCH, bad, bad, bad, open_page, bad, propose("s1", 680, "P1")],
        max_steps=9,
        candidates=2,
    )
    result = pipeline.run(QUESTION, "repeat-quote", tau=TAU)
    assert "failed quote" in result.steps[2].action_taken
    assert "Add $ only if the page shows it" in llm.prompts[5]
    assert result.steps[3].action_taken.startswith("OPEN P1")
    assert "candidate 2 of 2" in result.steps[4].action_taken
    assert result.verified and result.final_numeric == 680
    assert result.num_steps == 9


def test_guided_can_fill_six_lookup_slots_after_a_search() -> None:
    ids = [f"s{i}" for i in range(1, 7)]
    slots = [dict(S1, id=key) for key in ids]
    slots.append({"id": "s7", "formula": " + ".join(ids), "unit": "tỷ"})
    replies = [{"slots": slots, "answer": "s7"}, SEARCH, SEARCH]
    for key in ids:
        replies.extend([propose(key, 680, "P1"), SEARCH])
    pipeline, _ = guided(replies, max_steps=9, candidates=2)
    result = pipeline.run(QUESTION, "six-lookups", tau=TAU)
    assert result.verified and result.final_numeric == 6 * 680
    assert result.num_steps == 1 + 7 * 2


def test_the_page_that_is_open_is_not_opened_again() -> None:
    open_p1 = {"action": "OPEN", "page": "P1"}
    pipeline, _ = guided(
        [
            SLOTS_ONE,
            SEARCH, SEARCH, SEARCH,
            open_p1, open_p1, open_p1,
            open_p1, propose("s1", 680, "P1"), open_p1,
        ],
        max_steps=3,
    )  # fmt: skip

    result = pipeline.run(QUESTION, "g8", tau=TAU)

    assert [step.action_taken for step in result.steps][1:] == [
        'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2 | phi 0.00 -> 0.00 | candidate 1 of 3',
        "OPEN P1 | phi 0.00 -> 0.00 | candidate 1 of 3",
        "PROPOSE s1 = 680 tỷ (P1) -> passed all checks | phi 0.00 -> 1.00 | candidate 2 of 3",
        "answered",
    ]

    again, _ = react([SLOTS_ONE, SEARCH, open_p1, open_p1, {"action": "OPEN", "page": "P2"}, open_p1])
    lines = [step.action_taken for step in again.run(QUESTION, "q8", tau=TAU).steps]
    assert lines[3] == (
        "OPEN P1: this page is already open in full. Not carried out: "
        "PROPOSE from it or OPEN another page"
    )
    assert lines[4:6] == ["OPEN P2", "OPEN P1"]  # going back to a page is still allowed


def test_a_search_shows_its_pages_within_one_shared_budget_of_text() -> None:
    long_page = D1.model_copy(update={"text": D1.text + "x" * 5000})
    llm = ScriptedLLM([SLOTS_ONE, SEARCH, {"action": "REFUSE", "reason": "stop"}])
    pipeline = ReActPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment([long_page, D2], tau=tau),
        config=AgentConfig(max_steps=4, search_chars=2000),
    )

    pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4i", tau=TAU)

    after_search = llm.prompts[2]
    # Two pages share 2000 characters: the long page is cut at 1000, the short one is whole.
    assert "x" * 900 in after_search and "x" * 1001 not in after_search
    assert D2.text in after_search


def test_search_filters_are_kept_only_in_a_form_the_index_knows() -> None:
    loose = {"action": "SEARCH", "query": "lợi nhuận", "ticker": "a.b.c", "period": "last year", "scope": "group"}
    unknown = {"action": "SEARCH", "query": "lợi nhuận", "ticker": "XYZ", "period": "FY2023", "scope": "hợp nhất"}
    pipeline, _ = react([SLOTS_ONE, loose, unknown])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q4h", tau=TAU)

    # "a.b.c" is the index's ABC; a period without a year and an unknown scope are dropped.
    assert result.steps[1].action_taken == 'SEARCH "lợi nhuận" [ABC] -> P1, P2'
    # A company the index does not hold is dropped, so the search is not emptied by it.
    assert result.steps[2].action_taken == 'SEARCH "lợi nhuận" [FY2023 | consolidated] -> P1 (no new page)'


def test_react_stops_at_the_step_budget() -> None:
    pipeline, llm = react([SLOTS_ONE], max_steps=4)

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q5", tau=TAU)

    assert result.num_steps == 5  # 1 slot call + 4 action steps
    assert result.verified is False
    assert result.steps[-1].action_taken == "refused (weak): s1: no claim was proposed"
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


def bare(slot: str, value: float, page: str, quote: str = QUOTE_D1) -> dict[str, Any]:
    """A claim the way the LLM often writes it: complete, but without "action": "PROPOSE"."""
    claim = propose(slot, value, page, quote)
    del claim["action"]
    return claim


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"slot": "s1", "value": 680, "quote": QUOTE_D1, "page": "P1"}, "PROPOSE"),
        ({"slot": "s1", "value": 0}, "PROPOSE"),  # zero is a value
        ({"slot": "s1"}, ""),  # a slot alone could be a CALC: not guessed
        ({"value": 680}, ""),
        ({"slot": "s1", "value": None}, ""),
        ({"slots": ["s1"], "step": 2}, ""),  # the LLM repeating the state
        ({"action": "search", "query": "q", "slot": "s1", "value": 1}, "SEARCH"),
        ({"action": "CALC", "slot": "s3"}, "CALC"),
    ],
)
def test_only_a_reply_with_a_slot_and_a_value_is_read_as_a_propose(
    payload: dict[str, Any], expected: str
) -> None:
    assert action_name(payload) == expected


def test_a_claim_written_without_an_action_is_recorded_like_a_propose() -> None:
    pipeline, _ = react([SLOTS_ONE, SEARCH, bare("s1", 680, "P1"), {"action": "ANSWER"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q7b", tau=TAU)

    assert result.steps[2].action_taken == "PROPOSE s1 = 680 tỷ (P1) -> recorded"
    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)


def test_a_reply_without_an_action_and_without_a_value_is_still_ignored() -> None:
    pipeline, _ = react([SLOTS_ONE, {"slot": "s1"}, {"slots": ["s1"], "step": 2}, {"action": "ANSWER"}])

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "q7c", tau=TAU)

    actions = [step.action_taken for step in result.steps][1:]
    assert actions[:2] == ["invalid action '': ignored", "invalid action '': ignored"]
    assert result.verified is False


def test_react_refuses_a_question_it_cannot_turn_into_slots() -> None:
    pipeline, _ = react([{"slots": []}, {"oops": 1}])

    result = pipeline.run("???", "q8", tau=TAU)

    assert result.verified is False
    assert result.num_steps == 2
    # The record keeps what the model wrote and why the program rejected the last attempt.
    assert result.steps[0].action_taken == "SLOTS rejected after 2 attempt(s)"
    assert result.steps[0].query == '[{"slots": []}, {"oops": 1}]'
    assert result.steps[1].action_taken == (
        'refused (not_understood): question not understood; "slots" must be a non-empty list'
    )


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


# --- VG-RAG ------------------------------------------------------------------------------

QUESTION = "Lợi nhuận sau thuế 2023 của ABC tăng bao nhiêu phần trăm?"
QUOTE_D2 = "Lợi nhuận sau thuế 420 310"
SEARCH_CONSOLIDATED = {"action": "SEARCH", "query": "lợi nhuận sau thuế", "scope": "hợp nhất"}
BEFORE_PUBLICATION = date(2024, 3, 1)


def guided(
    replies: list[dict[str, Any]], max_steps: int = 6, candidates: int = 3, **switches: Any
) -> tuple[VerifierGuidedPipeline, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    pipeline = VerifierGuidedPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment(PAGES, tau=tau),
        config=vg_rag_config(max_steps=max_steps, candidates=candidates, **switches),
    )
    return pipeline, llm


def test_index_lists_the_documents_that_can_hold_a_slot() -> None:
    env = InMemoryEnvironment(PAGES, tau=TAU)
    slot = Slot(slot_id="a", metric="lợi nhuận sau thuế", ticker="ABC", period="2023")

    assert env.index(slot) == ["d1"]
    # The 2023 report also prints the 2022 column, so it can hold the 2022 figure.
    assert env.index(slot.model_copy(update={"period": "2022"})) == ["d1"]
    assert env.index(slot.model_copy(update={"scope": "separate"})) == ["d2"]
    assert env.index(slot.model_copy(update={"ticker": "XYZ"})) == []
    assert env.index(slot.model_copy(update={"period": "2019"})) == []
    assert InMemoryEnvironment(PAGES, tau=BEFORE_PUBLICATION).index(slot) == []
    assert InMemoryEnvironment(PAGES, tau=None).index(slot) == ["d1", "d3"]


def test_retriever_environment_has_an_index_only_when_given_the_corpus_pages() -> None:
    retriever = _FakeRetriever([])
    slot = Slot(slot_id="a", metric="capital expenditures", ticker="3M", period="FY2018")
    pages = [page_from_chunk(_chunk("old__c0", "old"), default_scope="consolidated")]

    assert RetrieverEnvironment(retriever, ["3M"]).index(slot) is None
    env = RetrieverEnvironment(retriever, ["3M"], index_pages=pages)
    assert env.index(slot) == ["old__c0"]
    assert env.index(slot.model_copy(update={"period": "FY2021"})) == []
    # With a question date, a page without a publication date is locked out of the index too.
    assert RetrieverEnvironment(retriever, ["3M"], tau=TAU, index_pages=pages).index(slot) == []


def test_vg_rag_carries_out_the_candidate_with_the_highest_phi() -> None:
    pipeline, llm = guided(
        [
            SLOTS_GROWTH,
            SEARCH, SEARCH, SEARCH,
            propose("s1", 420, "P2", QUOTE_D2), propose("s1", 680, "P1"), SEARCH,
            propose("s2", 310, "P2", QUOTE_D2), SEARCH, propose("s2", 500, "P1"),
        ]
    )  # fmt: skip

    result = pipeline.run(QUESTION, "g1", tau=TAU)

    assert result.mode == "verifier_guided"
    assert result.verified is True
    assert result.final_numeric == pytest.approx(36.0)
    assert result.cited_chunk_ids == ["chunk-d1"]
    assert result.num_steps == 10  # 1 slot call + 3 steps x 3 candidates
    assert llm.temperatures == [None] + [0.7] * 9
    assert [step.action_taken for step in result.steps][1:] == [
        'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2 | phi 0.00 -> 0.00 | candidate 1 of 3',
        "PROPOSE s1 = 680 tỷ (P1) -> passed all checks | phi 0.00 -> 0.33 | candidate 2 of 3",
        "PROPOSE s2 = 500 tỷ (P1) -> passed all checks | phi 0.33 -> 1.00 | candidate 3 of 3",
        "answered",
    ]


def test_vg_rag_feedback_names_the_failed_check_and_the_agent_repairs_it() -> None:
    # The proposal's situation A: the first search leads the agent to the parent-company report.
    pipeline, llm = guided(
        [
            SLOTS_GROWTH,
            SEARCH,
            propose("s1", 420, "P2", QUOTE_D2),
            propose("s2", 310, "P2", QUOTE_D2),
            SEARCH_CONSOLIDATED,
            propose("s1", 680, "P1"),
            propose("s2", 500, "P1"),
        ],
        candidates=1,
    )

    result = pipeline.run(QUESTION, "g2", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(36.0)
    assert result.num_steps == 7
    assert llm.temperatures == [None] * 7  # one candidate per step: no sampling
    assert [step.action_taken for step in result.steps][1:] == [
        'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2 | phi 0.00 -> 0.00',
        "PROPOSE s1 = 420 tỷ (P2) -> failed scope | phi 0.00 -> 0.28",
        "PROPOSE s2 = 310 tỷ (P2) -> failed scope | phi 0.28 -> 0.83",  # 5/6, as in the proposal
        'SEARCH "lợi nhuận sau thuế" [consolidated] -> P1 (no new page) | phi 0.83 -> 0.83',
        "PROPOSE s1 = 680 tỷ (P1) -> passed all checks | phi 0.83 -> 0.89",
        "PROPOSE s2 = 500 tỷ (P1) -> passed all checks | phi 0.89 -> 1.00",
        "answered",
    ]

    after_search = llm.prompts[2]
    assert "[P1 | ABC | 2023 | hợp nhất | unit: tỷ đồng | fits: s1, s2]" in after_search
    assert "[P2 | ABC | 2023 | công ty mẹ | unit: tỷ đồng | fits no open slot]" in after_search
    assert "Verifier feedback" not in after_search
    assert "there is no ANSWER action here" in after_search

    after_failures = llm.prompts[4]
    assert "| consolidated | wanted unit: tỷ đồng -> not verified yet: the best claim failed scope" in after_failures
    assert (
        "[s1] The page belongs to a report of a different scope than the slot needs. "
        "The slot needs: consolidated. Next: SEARCH with the scope filter."
    ) in after_failures

    after_repair = llm.prompts[6]
    assert "-> verified: 680 tỷ" in after_repair
    feedback = after_repair.split("Verifier feedback")[1].split("On screen:")[0]
    assert "[s2]" in feedback and "[s1]" not in feedback


def test_vg_rag_refuses_at_once_when_no_document_is_published_yet() -> None:
    # The proposal's situation B: asked before any 2023 report is out.
    pipeline, llm = guided([SLOTS_GROWTH])

    result = pipeline.run(QUESTION, "g3", tau=BEFORE_PUBLICATION)

    assert result.verified is False
    assert result.num_steps == 1
    assert len(llm.prompts) == 1  # the slot call only: no step was spent
    assert result.steps[-1].action_taken == (
        "refused (strong): s1: no document for this slot is available at the question date; "
        "s2: no document for this slot is available at the question date"
    )


def test_without_strong_refusal_the_budget_is_spent_before_a_weak_refusal() -> None:
    pipeline, _ = guided([SLOTS_ONE], max_steps=2, candidates=2, strong_refusal=False)

    result = pipeline.run(QUESTION, "g4", tau=BEFORE_PUBLICATION)

    assert result.num_steps == 5  # 1 slot call + 2 steps x 2 candidates
    assert result.steps[-1].action_taken == "refused (weak): s1: no claim was proposed"


def test_vg_rag_does_not_accept_answer_before_phi_is_one() -> None:
    pipeline, _ = guided(
        [SLOTS_ONE, {"action": "ANSWER"}, SEARCH, propose("s1", 680, "P1")], candidates=1
    )

    result = pipeline.run(QUESTION, "g5", tau=TAU)

    assert result.steps[1].action_taken == (
        "ANSWER not accepted: not every slot is verified yet | phi 0.00 -> 0.00"
    )
    assert result.verified is True
    assert result.num_steps == 4  # the system answered by itself right after the passing claim


def test_a_reply_that_cannot_be_carried_out_is_not_a_candidate() -> None:
    pipeline, _ = guided(
        [
            SLOTS_ONE,
            {"action": "DANCE"}, {"action": "ANSWER"}, SEARCH,
            {"action": "OPEN", "page": "P2"}, {"action": "OPEN", "page": "P1"}, SEARCH,
            {"action": "DANCE"}, {"action": "DANCE"}, {"action": "OPEN", "page": "P9"},
        ],
        max_steps=3,
    )  # fmt: skip

    result = pipeline.run(QUESTION, "g6", tau=TAU)

    assert [step.action_taken for step in result.steps][1:] == [
        'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2 | phi 0.00 -> 0.00 | candidate 3 of 3',
        "OPEN P2 | phi 0.00 -> 0.00 | candidate 1 of 3",  # a tie: the first candidate wins
        "invalid action 'DANCE': ignored | phi 0.00 -> 0.00 | candidate 1 of 3",
        "refused (weak): s1: no claim was proposed",
    ]


def test_vg_rag_judges_and_chooses_a_claim_written_without_an_action() -> None:
    pipeline, _ = guided(
        [
            SLOTS_ONE,
            SEARCH, SEARCH, SEARCH,
            SEARCH, bare("s1", 420, "P2", QUOTE_D2), bare("s1", 680, "P1"),
        ]
    )  # fmt: skip

    result = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", "g6b", tau=TAU)

    actions = [step.action_taken for step in result.steps][1:]
    # The claim from the parent-company page fails a check, the other passes all six: the
    # verifier's verdict decides between them, exactly as for claims written with the action.
    assert actions[1].startswith("PROPOSE s1 = 680 tỷ (P1) -> passed all checks")
    assert actions[1].endswith("candidate 3 of 3")
    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)


def test_a_verified_slot_keeps_its_claim() -> None:
    pipeline, llm = guided(
        [
            SLOTS_GROWTH,
            SEARCH,
            propose("s1", 680, "P1"),
            propose("s1", 420, "P2", QUOTE_D2),
            propose("s2", 500, "P1"),
        ],
        candidates=1,
    )

    result = pipeline.run(QUESTION, "g7", tau=TAU)

    assert result.steps[3].action_taken == "PROPOSE s1 = 420 tỷ (P2) -> failed scope | phi 0.33 -> 0.33"
    assert "-> verified: 680 tỷ" in llm.prompts[4]
    assert result.final_numeric == pytest.approx(36.0)


def test_switching_feedback_off_leaves_selection_only() -> None:
    pipeline, llm = guided(
        [SLOTS_ONE, SEARCH, SEARCH, propose("s1", 420, "P2", QUOTE_D2), propose("s1", 680, "P1")],
        max_steps=2,
        candidates=2,
        feedback=False,
        tag_pages=False,
    )

    result = pipeline.run(QUESTION, "g8", tau=TAU)

    assert result.verified is True
    assert result.steps[2].action_taken == (
        "PROPOSE s1 = 680 tỷ (P1) -> recorded | phi 0.00 -> 1.00 | candidate 2 of 2"
    )
    assert all("Verifier feedback" not in prompt for prompt in llm.prompts)
    assert all("fits" not in prompt for prompt in llm.prompts)


def test_the_agent_may_still_refuse_under_vg_rag() -> None:
    pipeline, _ = guided(
        [SLOTS_ONE, SEARCH, {"action": "REFUSE", "reason": "not found"}], candidates=1
    )

    result = pipeline.run(QUESTION, "g9", tau=TAU)

    assert result.verified is False
    assert result.steps[-1].action_taken == "refused (agent): not found; s1: no claim was proposed"


def test_react_and_vg_rag_accept_a_claim_under_the_same_rule() -> None:
    # The same actions end the same way: guidance changes the path, not what counts as verified.
    script = [SLOTS_ONE, SEARCH, propose("s1", 420, "P2", QUOTE_D2), {"action": "ANSWER"}]
    plain, _ = react(list(script), max_steps=3)
    with_guidance, _ = guided(list(script), max_steps=3, candidates=1)

    assert plain.run(QUESTION, "g10", tau=TAU).steps[-1].action_taken == (
        "refused (weak): s1: failed scope"
    )
    assert with_guidance.run(QUESTION, "g10", tau=TAU).steps[-1].action_taken == (
        "refused (weak): s1: failed scope"
    )


# --- Self-Eval Search --------------------------------------------------------------------

ACCEPT = {"missing": []}
WRONG_SCOPE = {"missing": ["scope"]}
WRONG_NUMBER = {"missing": ["num"]}
JUDGE_QUESTION = "Is the claim correct and fully supported"


def in_memory(tau: date | None) -> InMemoryEnvironment:
    return InMemoryEnvironment(PAGES, tau=tau)


def self_eval(
    replies: list[dict[str, Any]], max_steps: int = 6, candidates: int = 3, **switches: Any
) -> tuple[SelfEvalSearchPipeline, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    pipeline = SelfEvalSearchPipeline(
        llm=llm,
        environment_factory=in_memory,
        config=vg_rag_config(max_steps=max_steps, candidates=candidates, **switches),
    )
    return pipeline, llm


def test_llm_judge_turns_the_reply_into_the_six_answers() -> None:
    every_content_check = ["quote", "num", "ent", "per", "scope"]

    assert verdict_from_reply({"missing": []}, D2).passed is True
    assert verdict_from_reply({"missing": ["Scope ", "num"]}, D2).failed == ["num", "scope"]
    assert verdict_from_reply({"missing": ["scope"]}, D2).g == pytest.approx(5 / 6)
    # A judgment that cannot be read, or names a problem outside the list, verifies nothing.
    assert verdict_from_reply({"missing": ["the number looks wrong"]}, D2).failed == every_content_check
    assert verdict_from_reply({"answer": "fine"}, D2).failed == every_content_check
    assert verdict_from_reply("yes", D2).failed == every_content_check
    assert verdict_from_reply({"missing": []}, None).failed == ["time"]

    claim = Claim(slot_id="s1", value=420, unit="tỷ", quote=QUOTE_D2, doc_id="d2", page=9)
    slot = Slot(slot_id="s1", metric="lợi nhuận sau thuế", ticker="ABC", period="2023")
    llm = ScriptedLLM([WRONG_SCOPE])

    assert LLMJudge(llm)(claim, slot, D2, TAU).failed == ["scope"]
    prompt = llm.prompts[0]
    assert JUDGE_QUESTION in prompt
    assert "Slot s1: lợi nhuận sau thuế | company ABC | period 2023 | scope consolidated" in prompt
    assert "Claim: 420 tỷ" in prompt
    assert f'Quote: "{QUOTE_D2}"' in prompt
    assert "Cited page [ABC | 2023 | công ty mẹ | unit: tỷ đồng]:" in prompt
    assert '- "scope": the report scope of the page' in prompt


def test_self_eval_differs_from_vg_rag_only_in_the_judge() -> None:
    rules = VerifierGuidedPipeline(ScriptedLLM([]), in_memory)
    self_judged = SelfEvalSearchPipeline(ScriptedLLM([]), in_memory)

    assert self_judged.config == rules.config
    assert self_judged.config.call_budget == 18  # T x N, on top of the slot call
    assert (rules.judge_cost, self_judged.judge_cost) == (0, 1)
    assert isinstance(self_judged.judge, LLMJudge)


def test_self_eval_stops_when_the_llm_is_satisfied_but_the_final_check_uses_the_rules() -> None:
    # The LLM accepts the parent-company figure; the rule checks fail its scope.
    pipeline, _ = self_eval(
        [SLOTS_ONE, SEARCH, propose("s1", 420, "P2", QUOTE_D2), ACCEPT], candidates=1
    )

    result = pipeline.run(QUESTION, "e1", tau=TAU)

    assert result.mode == "self_eval"
    assert result.verified is False
    assert result.num_steps == 4  # slot call + 2 actions + 1 judgment
    assert [step.action_taken for step in result.steps][1:] == [
        'SEARCH "lợi nhuận sau thuế 2023" -> P1, P2 | phi 0.00 -> 0.00',
        "PROPOSE s1 = 420 tỷ (P2) -> passed all checks | phi 0.00 -> 1.00",
        "refused (weak): s1: failed scope",
    ]


def test_self_eval_feedback_uses_the_same_fixed_sentences() -> None:
    pipeline, llm = self_eval(
        [
            SLOTS_ONE,
            SEARCH,
            propose("s1", 420, "P2", QUOTE_D2), WRONG_SCOPE,
            SEARCH_CONSOLIDATED,
            propose("s1", 680, "P1"), ACCEPT,
        ],
        candidates=1,
    )  # fmt: skip

    result = pipeline.run(QUESTION, "e2", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)
    assert result.num_steps == 7  # slot call + 4 actions + 2 judgments
    assert JUDGE_QUESTION in llm.prompts[3]
    assert "The slot needs: consolidated. Next: SEARCH with the scope filter." in llm.prompts[4]


def test_self_eval_chooses_among_candidates_by_the_llm_verdicts() -> None:
    pipeline, _ = self_eval(
        [
            SLOTS_ONE,
            SEARCH, SEARCH, SEARCH,
            propose("s1", 420, "P2", QUOTE_D2), propose("s1", 680, "P1"), SEARCH,
            WRONG_SCOPE, ACCEPT,
        ]
    )  # fmt: skip

    result = pipeline.run(QUESTION, "e3", tau=TAU)

    assert result.verified is True
    assert result.num_steps == 9  # slot call + 2 steps x 3 candidates + 2 judgments
    assert result.steps[2].action_taken == (
        "PROPOSE s1 = 680 tỷ (P1) -> passed all checks | phi 0.00 -> 1.00 | candidate 2 of 3"
    )


def test_self_eval_pays_for_judging_inside_the_same_budget() -> None:
    guesses = [propose("s1", value, "P1") for value in range(1, 16)]  # none is on the page
    searches = [SEARCH, SEARCH, SEARCH]

    # VG-RAG: judging is free, so all 6 steps of 3 candidates fit in the 19 calls.
    rules, _ = guided([SLOTS_ONE, *searches, *guesses])
    by_rules = rules.run(QUESTION, "e4", tau=TAU)
    assert by_rules.num_steps == 19
    assert len(by_rules.steps) == 1 + 6 + 1  # slots, 6 action steps, final check

    # Self-Eval: a step of 3 PROPOSE candidates costs 3 + 3 calls, so only 4 steps fit.
    script = [
        SLOTS_ONE,
        *searches,
        *guesses[0:3], WRONG_NUMBER, WRONG_NUMBER, WRONG_NUMBER,
        *guesses[3:6], WRONG_NUMBER, WRONG_NUMBER, WRONG_NUMBER,
        guesses[6], WRONG_NUMBER,
    ]  # fmt: skip
    judged, llm = self_eval(script)
    by_llm = judged.run(QUESTION, "e4", tau=TAU)

    assert by_llm.num_steps == 18  # never more than 19
    assert len(llm.prompts) == 18
    assert len(by_llm.steps) == 1 + 4 + 1
    # With 3 calls left only one candidate can be both written and judged in the last step.
    assert by_llm.steps[4].action_taken == "PROPOSE s1 = 7 tỷ (P1) -> failed num | phi 0.83 -> 0.83"
    assert by_llm.steps[-1].action_taken == "refused (weak): s1: failed num"


def test_the_same_claim_is_judged_once() -> None:
    same = propose("s1", 420, "P2", QUOTE_D2)
    pipeline, llm = self_eval(
        [SLOTS_ONE, SEARCH, SEARCH, SEARCH, same, same, same, WRONG_SCOPE], max_steps=3
    )

    pipeline.run(QUESTION, "e5", tau=TAU)

    assert sum(JUDGE_QUESTION in prompt for prompt in llm.prompts) == 1


def test_self_eval_keeps_the_index_refusal() -> None:
    pipeline, llm = self_eval([SLOTS_ONE])

    result = pipeline.run(QUESTION, "e6", tau=BEFORE_PUBLICATION)

    assert len(llm.prompts) == 1
    assert result.steps[-1].action_taken.startswith("refused (strong): s1: no document")


# --- single pass and Retry-on-Reject -----------------------------------------------------

FROM_PARENT = {"claims": [propose("s1", 420, "P2", QUOTE_D2), propose("s2", 310, "P2", QUOTE_D2)]}
FROM_CONSOLIDATED = {"claims": [propose("s1", 680, "P1"), propose("s2", 500, "P1")]}
NEW_SEARCH = {"query": "lợi nhuận sau thuế hợp nhất", "scope": "hợp nhất"}
REJECTED = "The last pass was rejected by the final check: "
ALL_REJECTED = "s1: failed scope; s2: failed scope; s3: cannot be computed from its operands"
FIRST_SEARCH = f'PASS 1 | SEARCH "{QUESTION}" -> P1, P2'


def single_pass(
    replies: list[dict[str, Any]], final_check: bool = True
) -> tuple[SinglePassPipeline, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    return SinglePassPipeline(llm, in_memory, final_check=final_check), llm


def retry(replies: list[dict[str, Any]], **settings: Any) -> tuple[RetryOnRejectPipeline, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    return RetryOnRejectPipeline(llm, in_memory, config=retry_config(**settings)), llm


def actions(result: Any) -> list[str]:
    return [step.action_taken for step in result.steps][1:]  # without the slots line


def test_single_pass_is_one_search_one_generation_and_the_final_check() -> None:
    pipeline, llm = single_pass([SLOTS_GROWTH, FROM_CONSOLIDATED])

    result = pipeline.run(QUESTION, "t1", tau=TAU)

    assert result.mode == "single_pass_checked"
    assert result.verified is True
    assert result.final_numeric == pytest.approx(36.0)
    assert result.final_unit == "%"
    assert result.num_steps == 2  # the slot call and the generation
    assert result.cited_chunk_ids == ["chunk-d1"]
    assert actions(result) == [
        FIRST_SEARCH,
        "PASS 1 | PROPOSE s1 = 680 tỷ (P1) -> passed all checks; "
        "PROPOSE s2 = 500 tỷ (P1) -> passed all checks | phi 1.00",
        "answered",
    ]
    prompt = llm.prompts[1]
    assert "Pages found:" in prompt
    assert "[P1 | ABC | 2023 | hợp nhất | unit: tỷ đồng]" in prompt
    assert "Lợi nhuận sau thuế 680 500" in prompt and "Lợi nhuận sau thuế 420 310" in prompt
    assert "- s1 (lookup): lợi nhuận sau thuế | ABC | 2023 | consolidated" in prompt
    assert REJECTED not in prompt


def test_single_pass_refuses_when_the_final_check_rejects_and_does_not_try_again() -> None:
    pipeline, llm = single_pass([SLOTS_GROWTH, FROM_PARENT])

    result = pipeline.run(QUESTION, "t2", tau=TAU)

    assert result.verified is False
    assert result.final_answer == REFUSED_TEXT
    assert len(llm.prompts) == result.num_steps == 2
    assert actions(result) == [
        FIRST_SEARCH,
        "PASS 1 | PROPOSE s1 = 420 tỷ (P2) -> failed scope; "
        "PROPOSE s2 = 310 tỷ (P2) -> failed scope | phi 0.83",
        f"refused (weak): {ALL_REJECTED}",
    ]


def test_single_pass_without_the_final_check_takes_the_claims_as_written() -> None:
    pipeline, _ = single_pass([SLOTS_GROWTH, FROM_PARENT], final_check=False)

    result = pipeline.run(QUESTION, "t3", tau=TAU)

    assert result.mode == "single_pass_unchecked"
    assert result.verified is True  # it answers: the parent-company figures were never checked
    assert result.final_numeric == pytest.approx((420 - 310) / 310 * 100)
    assert actions(result) == [
        FIRST_SEARCH,
        "PASS 1 | PROPOSE s1 = 420 tỷ (P2) -> recorded; PROPOSE s2 = 310 tỷ (P2) -> recorded",
        "answered",
    ]

    nothing, _ = single_pass([SLOTS_GROWTH, {"claims": []}], final_check=False)
    empty = nothing.run(QUESTION, "t3", tau=TAU)
    assert empty.verified is False
    assert actions(empty)[-2:] == [
        "PASS 1 | no claim was written",
        "refused (weak): s1: no claim was proposed; s2: no claim was proposed",
    ]


def test_the_first_pass_of_retry_on_reject_is_the_single_pass() -> None:
    once, _ = single_pass([SLOTS_GROWTH, FROM_CONSOLIDATED])
    again, llm = retry([SLOTS_GROWTH, FROM_CONSOLIDATED])

    first = once.run(QUESTION, "t4", tau=TAU)
    second = again.run(QUESTION, "t4", tau=TAU)

    assert second.mode == "retry_on_reject"
    assert actions(second) == actions(first)
    assert (second.final_numeric, second.num_steps) == (first.final_numeric, first.num_steps)
    assert len(llm.prompts) == 2  # accepted at once: no retry, no extra call


def test_retry_on_reject_runs_the_whole_pass_again_with_the_reasons() -> None:
    pipeline, llm = retry([SLOTS_GROWTH, FROM_PARENT, NEW_SEARCH, FROM_CONSOLIDATED])

    result = pipeline.run(QUESTION, "t5", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(36.0)
    assert result.num_steps == 4  # slots, claims, new search, claims
    assert actions(result) == [
        FIRST_SEARCH,
        "PASS 1 | PROPOSE s1 = 420 tỷ (P2) -> failed scope; "
        "PROPOSE s2 = 310 tỷ (P2) -> failed scope | phi 0.83",
        'PASS 2 | SEARCH "lợi nhuận sau thuế hợp nhất" [consolidated] -> P1 (no new page)',
        "PASS 2 | PROPOSE s1 = 680 tỷ (P1) -> passed all checks; "
        "PROPOSE s2 = 500 tỷ (P1) -> passed all checks | phi 1.00",
        "answered",
    ]
    feedback = "The slot needs: consolidated. Next: SEARCH with the scope filter."
    search_prompt, read_prompt = llm.prompts[2], llm.prompts[3]
    # The reasons arrive only now, after the whole first pass.
    assert REJECTED not in llm.prompts[1]
    for prompt in (search_prompt, read_prompt):
        assert REJECTED + ALL_REJECTED in prompt
        assert feedback in prompt
    assert f'Searches so far:\n1. SEARCH "{QUESTION}" -> P1, P2' in search_prompt
    assert '"scope": "<optional>"' in search_prompt
    # The second pass reads only what its own search returned.
    assert "Lợi nhuận sau thuế 680 500" in read_prompt
    assert "Lợi nhuận sau thuế 420 310" not in read_prompt


def test_retry_on_reject_keeps_a_slot_that_already_passed() -> None:
    mixed = {"claims": [propose("s1", 680, "P1"), propose("s2", 310, "P2", QUOTE_D2)]}
    only_s2 = {"claims": [propose("s2", 500, "P1")]}
    pipeline, llm = retry([SLOTS_GROWTH, mixed, NEW_SEARCH, only_s2])

    result = pipeline.run(QUESTION, "t6", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(36.0)
    assert REJECTED + "s2: failed scope; s3: cannot be computed from its operands" in llm.prompts[2]
    assert "| consolidated | wanted unit: tỷ đồng -> verified: 680 tỷ" in llm.prompts[3]
    assert "the best claim failed scope" in llm.prompts[3]
    # The reply shape of the second pass asks only for the slot that is still open.
    shape = llm.prompts[3].split('{"claims": [')[1]
    assert '{"slot": "s2", "value": <number>' in shape and '"slot": "s1"' not in shape


def test_the_reading_prompt_spells_out_one_claim_line_for_every_open_slot() -> None:
    pipeline, llm = single_pass([SLOTS_GROWTH, FROM_CONSOLIDATED])

    pipeline.run(QUESTION, "t6b", tau=TAU)

    prompt = llm.prompts[1]
    assert prompt.count('{"claims": [') == 1
    shape = prompt.split('{"claims": [')[1]
    # One line for each lookup slot, in the order of the slot list; none for the derived slot.
    assert shape.index('{"slot": "s1", "value": <number>') < shape.index('{"slot": "s2", "value": <number>')
    assert '"slot": "s3"' not in shape
    assert "Write one claim for EACH lookup slot" in prompt
    assert reply_shape(["s1"]).count('"slot"') == 1


def test_one_bare_claim_fills_one_slot_only() -> None:
    """What qwen3:4b wrote before the reply shape was spelled out: one claim, no list."""
    pipeline, _ = single_pass([SLOTS_GROWTH, propose("s1", 680, "P1")], final_check=False)

    result = pipeline.run(QUESTION, "t6c", tau=TAU)

    assert result.verified is False
    assert actions(result)[-2:] == [
        "PASS 1 | PROPOSE s1 = 680 tỷ (P1) -> recorded",
        "refused (weak): s2: no claim was proposed",
    ]


def test_retry_on_reject_stays_inside_the_budget() -> None:
    wrong = {"claims": [propose("s1", 1, "P1")]}  # 1 is not in the quote
    pipeline, llm = retry([SLOTS_ONE, wrong])  # afterwards the scripted LLM writes no claim

    result = pipeline.run(QUESTION, "t7", tau=TAU)

    assert pipeline.config.max_passes == 9
    assert len(llm.prompts) == result.num_steps == 18  # 1 + 1 + 8 retries x 2, never above 19
    assert sum(action.startswith("PASS") for action in actions(result)) == 9 * 2
    assert actions(result)[-2:] == [
        "PASS 9 | no claim was written | phi 0.83",
        "refused (weak): s1: failed num",
    ]

    fewer, _ = retry([SLOTS_ONE, wrong], call_budget=6)
    assert fewer.config.max_passes == 3
    assert fewer.run(QUESTION, "t7", tau=TAU).num_steps == 6  # 1 + 1 + 2 x 2


def test_retry_searches_with_the_question_again_when_no_search_is_written() -> None:
    pipeline, _ = retry([SLOTS_GROWTH, FROM_PARENT, {"note": "no idea"}, FROM_CONSOLIDATED])

    result = pipeline.run(QUESTION, "t8", tau=TAU)

    assert actions(result)[2] == f'PASS 2 | SEARCH "{QUESTION}" -> P1, P2 (no new page)'
    assert result.verified is True


def test_claims_that_cannot_be_read_are_reported_and_do_not_stop_the_pass() -> None:
    messy = {
        "claims": [
            {"slot": "s9", "value": 1, "page": "P1"},
            "not a claim",
            {"slot": "s1", "value": "many", "page": "P1"},
            {"slot": "s1", "value": 680, "unit": "tỷ", "quote": QUOTE_D1, "page": "P7"},
            {"slot": "s1", "value": "680", "unit": "tỷ", "quote": QUOTE_D1, "page": "P1"},
        ]
    }
    pipeline, _ = single_pass([SLOTS_ONE, messy])

    result = pipeline.run(QUESTION, "t9", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)
    line = actions(result)[1]
    assert "PROPOSE for 's9': not a lookup slot, ignored" in line
    assert "value 'many' is not a number, ignored" in line
    assert "unknown page ref 'P7', ignored" in line
    assert line.endswith("PROPOSE s1 = 680 tỷ (P1) -> passed all checks | phi 1.00")

    bare, _ = single_pass([SLOTS_ONE, propose("s1", 680, "P1")])  # one claim, no list around it
    assert bare.run(QUESTION, "t9", tau=TAU).verified is True


def test_turn_baselines_do_not_use_the_index_before_the_publication_date() -> None:
    once, llm = single_pass([SLOTS_ONE, {"claims": []}])

    result = once.run(QUESTION, "t10", tau=BEFORE_PUBLICATION)

    assert "(the search returned no page)" in llm.prompts[1]
    assert "Question date: 2024-03-01." in llm.prompts[1]
    assert actions(result) == [
        f'PASS 1 | SEARCH "{QUESTION}" -> no pages',
        "PASS 1 | no claim was written | phi 0.00",
        "refused (weak): s1: no claim was proposed",
    ]

    # Retry-on-Reject has no index to tell it the report does not exist: it spends its calls.
    again, _ = retry([SLOTS_ONE])
    spent = again.run(QUESTION, "t10", tau=BEFORE_PUBLICATION)
    assert spent.num_steps == 18
    assert actions(spent)[-1] == "refused (weak): s1: no claim was proposed"


# --- Adaptive VG-RAG ---------------------------------------------------------------------


def adaptive_guided(
    replies: list[dict[str, Any]],
    pages: list[SourcePage] | None = None,
    **switches: Any,
) -> tuple[VerifierGuidedPipeline, ScriptedLLM]:
    llm = ScriptedLLM(replies)
    corpus = PAGES if pages is None else pages
    pipeline = VerifierGuidedPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment(corpus, tau=tau),
        config=vg_rag_adaptive_config(**switches),
    )
    return pipeline, llm


def _n_lookup_slots(count: int, with_derived: bool = False) -> dict[str, Any]:
    ids = [f"s{i}" for i in range(1, count + 1)]
    slots: list[dict[str, Any]] = [dict(S1, id=key) for key in ids]
    if with_derived:
        answer = f"s{count + 1}"
        slots.append({"id": answer, "formula": " + ".join(ids), "unit": "tỷ"})
        return {"slots": slots, "answer": answer}
    return {"slots": slots, "answer": "s1"}


def test_adaptive_step_width_uses_only_observable_budget_open_slots_and_progress() -> None:
    # b = 0 stops before requesting generation.
    assert adaptive_step_width(budget_left=0, open_slots=2, prev_progress=True) == (2, 0)
    assert adaptive_step_width(budget_left=0, open_slots=2, prev_progress=False) == (3, 0)
    # Section 4 examples: (b=5, u=4) -> N=1; (b=8, u=2, stall) -> N=3.
    assert adaptive_step_width(budget_left=5, open_slots=4, prev_progress=True) == (2, 1)
    assert adaptive_step_width(budget_left=5, open_slots=4, prev_progress=False) == (3, 1)
    assert adaptive_step_width(budget_left=8, open_slots=2, prev_progress=False) == (3, 3)
    # b <= u reserves a single call for the current step without exceeding b.
    assert adaptive_step_width(budget_left=4, open_slots=4, prev_progress=False) == (3, 1)
    assert adaptive_step_width(budget_left=2, open_slots=4, prev_progress=False) == (3, 1)
    assert adaptive_step_width(budget_left=1, open_slots=1, prev_progress=False) == (3, 1)
    # Section 5 ablation: fixed k = 2 with reserve still protects open slots.
    assert adaptive_step_width(budget_left=8, open_slots=2, prev_progress=False, stall_candidates=2) == (2, 2)
    assert adaptive_step_width(budget_left=5, open_slots=4, prev_progress=False, stall_candidates=2) == (2, 1)


def test_adaptive_stops_before_generation_when_budget_is_zero() -> None:
    pipeline, llm = adaptive_guided([SLOTS_ONE, SEARCH], call_budget=0)

    result = pipeline.run(QUESTION, "a-b0", tau=TAU)

    assert result.mode == "vg_rag_adaptive"
    assert result.verified is False
    assert result.num_steps == 1  # slot call only; no action generation requested
    assert len(llm.prompts) == 1
    assert actions(result) == ["refused (weak): s1: no claim was proposed"]


def test_adaptive_allocates_one_candidate_when_budget_is_at_or_below_open_slots() -> None:
    slots_four = _n_lookup_slots(4)
    # b = 3 < u = 4: spends 1 call per step, never exceeds b, deterministic temperature.
    pipeline, llm = adaptive_guided(
        [
            slots_four,
            SEARCH,
            {"action": "OPEN", "page": "P1"},
            propose("s1", 680, "P1"),
            propose("s2", 680, "P1"),  # must never be requested
        ],
        call_budget=3,
    )

    result = pipeline.run(QUESTION, "a-bleq", tau=TAU)

    assert result.verified is False
    assert result.num_steps == 4  # 1 slot call + 3 single-candidate steps
    assert len(llm.prompts) == 4
    assert llm.temperatures == [None, None, None, None]
    lines = actions(result)
    assert "policy adaptive(init) b=3->2 u=4 k=2 N=1 cost=1 new_pages=2" in lines[0]
    assert "policy adaptive(progress) b=2->1 u=4 k=2 N=1 cost=1 new_pages=0" in lines[1]
    assert "policy adaptive(stall) b=1->0 u=4 k=3 N=1 cost=1 new_pages=0" in lines[2]
    assert "Call budget left: 3 (this step uses 1)" in llm.prompts[1]
    assert "Steps left (at most): 3" in llm.prompts[1]
    assert lines[-1].startswith("refused (weak): s2: no claim was proposed")


def test_adaptive_reserves_budget_at_b5_u4_and_completes_all_four_slots() -> None:
    slots_four = _n_lookup_slots(4, with_derived=True)
    # b = 5, u = 4: reserve clamps N = min(k, max(1, 5 - 4)) = 1 so 1 SEARCH + 4 PROPOSE fits.
    pipeline, llm = adaptive_guided(
        [
            slots_four,
            SEARCH,
            propose("s1", 680, "P1"),
            propose("s2", 680, "P1"),
            propose("s3", 680, "P1"),
            propose("s4", 680, "P1"),
        ],
        call_budget=5,
    )

    result = pipeline.run(QUESTION, "a-b5u4", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(4 * 680.0)
    assert result.num_steps == 6  # 1 slot call + 5 single-candidate steps
    assert llm.temperatures == [None] * 6
    lines = actions(result)
    assert "policy adaptive(init) b=5->4 u=4 k=2 N=1 cost=1 new_pages=2" in lines[0]
    assert "policy adaptive(progress) b=4->3 u=4 k=2 N=1 cost=1 new_pages=0" in lines[1]
    assert "policy adaptive(progress) b=3->2 u=3 k=2 N=1 cost=1 new_pages=0" in lines[2]
    assert "policy adaptive(progress) b=2->1 u=2 k=2 N=1 cost=1 new_pages=0" in lines[3]
    assert "policy adaptive(progress) b=1->0 u=1 k=2 N=1 cost=1 new_pages=0" in lines[4]
    assert lines[5] == "answered"
    assert "Call budget left: 5 (this step uses 1)" in llm.prompts[1]
    assert "Steps left (at most): 5" in llm.prompts[1]


def test_adaptive_tracks_new_pages_stall_and_phi_increase_and_prompt_budget_distinction() -> None:
    # Add a third page with distinct keyword so a later SEARCH discovers a new page after a stall.
    extra_page = D1.model_copy(
        update={
            "doc_id": "d4",
            "page": 5,
            "text": "Ghi chú đặc biệt: doanh thu phụ trợ 100 tỷ đồng.",
            "source_id": "chunk-d4",
        }
    )
    search_extra = {"action": "SEARCH", "query": "doanh thu phụ trợ"}
    open_p1 = {"action": "OPEN", "page": "P1"}
    bad_scope = propose("s1", 420, "P2", QUOTE_D2)  # fails scope -> Phi increases 0.00 -> 0.28, u stays 2
    bad_num = propose("s1", 999, "P2", QUOTE_D2)  # lower g than bad_scope -> no Phi gain

    # Start with call_budget = 14 so after step 1 (N=2, b=14->12), step 2 (OPEN, N=2, b=12->10 -> stall),
    # wait: start at call_budget = 12 so step 1 (N=2, b=12->10, new_pages=2), step 2 (OPEN, N=2, b=10->8, stall),
    # step 3 hits exact Section 4 example b=8, u=2, stall -> k=3, N=3 (b=8->5)!
    pipeline, llm = adaptive_guided(
        [
            SLOTS_GROWTH,
            # Step 1 (init, b=12, u=2 -> k=2, N=2): SEARCH finds P1, P2 (new_pages=2 -> progress)
            SEARCH, SEARCH,
            # Step 2 (progress, b=10, u=2 -> k=2, N=2): OPEN P1 (new_pages=0, phi unchanged -> stall)
            open_p1, open_p1,
            # Step 3 (stall, b=8, u=2 -> k=3, N=3): SEARCH finds new page P3 (new_pages=1 -> progress!)
            search_extra, search_extra, search_extra,
            # Step 4 (progress, b=5, u=2 -> k=2, N=2): bad_num fails worse/none -> wait, bad_scope raises phi!
            # First test stall again via bad_num? Wait: bad_num has g=4/6 > 0 so it would raise phi!
            # Instead repeat an invalid action at step 4 to stall (b=5->3, u=2 -> k=2, N=2 -> stall),
            {"action": "DANCE"}, {"action": "DANCE"},
            # Step 5 (stall, b=3, u=2 -> k=3, N=min(3, max(1, 3-2))=1): bad_scope raises Phi 0.00 -> 0.28!
            bad_scope,
            # Step 6 (progress from Phi gain, b=2, u=2 -> k=2, N=1): bad_num does not raise Phi -> stall
            bad_num,
            # Step 7 (stall, b=1, u=2 -> k=3, N=1): REFUSE early / exhausts budget
            propose("s1", 680, "P1"),
        ],
        pages=[D1, D2, extra_page],
        call_budget=12,
    )  # fmt: skip

    result = pipeline.run(QUESTION, "a-progress", tau=TAU)

    lines = actions(result)
    assert "policy adaptive(init) b=12->10 u=2 k=2 N=2 cost=2 new_pages=2" in lines[0]
    assert "policy adaptive(progress) b=10->8 u=2 k=2 N=2 cost=2 new_pages=0" in lines[1]
    assert "policy adaptive(stall) b=8->5 u=2 k=3 N=3 cost=3 new_pages=1" in lines[2]
    assert "policy adaptive(progress) b=5->3 u=2 k=2 N=2 cost=2 new_pages=0" in lines[3]
    assert "phi 0.00 -> 0.28" in lines[4]
    assert "policy adaptive(stall) b=3->2 u=2 k=3 N=1 cost=1 new_pages=0" in lines[4]
    # Phi increased in step 5 even though u stayed 2 -> step 6 resets k=2 (progress).
    assert "phi 0.28 -> 0.28" in lines[5]
    assert "policy adaptive(progress) b=2->1 u=2 k=2 N=1 cost=1 new_pages=0" in lines[5]
    assert "policy adaptive(stall) b=1->0 u=2 k=3 N=1 cost=1 new_pages=0" in lines[6]
    assert result.num_steps == 1 + 12  # exact budget spent, never exceeded
    assert last_phi(result) == pytest.approx(0.33)
    assert step_marks(result) == "S O S ? P- P- P+"

    # Prompt distinguishes remaining call budget from executable steps (b=8, N=3 -> at most 6 steps).
    step3_prompt = llm.prompts[1 + 2 + 2]
    assert "Call budget left: 8 (this step uses 3)" in step3_prompt
    assert "Steps left (at most): 6" in step3_prompt
    # Temperature is 0.7 when N > 1 and None when N == 1 (and slot call is None).
    assert llm.temperatures == [None] + [0.7] * 2 + [0.7] * 2 + [0.7] * 3 + [0.7] * 2 + [None] * 3


def test_adaptive_stops_early_on_phi_one_and_on_agent_refusal() -> None:
    # Early stop at Phi = 1.0.
    solved, llm_solved = adaptive_guided(
        [
            SLOTS_GROWTH,
            SEARCH, SEARCH,
            propose("s1", 420, "P2", QUOTE_D2), propose("s1", 680, "P1"),
            propose("s2", 500, "P1"), SEARCH,
        ]
    )  # fmt: skip
    res_ok = solved.run(QUESTION, "a-early-ok", tau=TAU)
    assert res_ok.verified is True
    assert res_ok.final_numeric == pytest.approx(36.0)
    assert res_ok.num_steps == 1 + 2 + 2 + 2  # stopped with 12 calls unused
    assert len(llm_solved.prompts) == 7
    assert actions(res_ok)[-1] == "answered"

    # Early stop on agent REFUSE.
    refused, llm_ref = adaptive_guided(
        [
            SLOTS_ONE,
            SEARCH, SEARCH,
            {"action": "REFUSE", "reason": "missing figure"},
            {"action": "REFUSE", "reason": "missing figure"},
        ]
    )  # fmt: skip
    res_ref = refused.run(QUESTION, "a-early-ref", tau=TAU)
    assert res_ref.verified is False
    assert res_ref.num_steps == 1 + 2 + 2
    assert len(llm_ref.prompts) == 5
    assert actions(res_ref)[-1] == "refused (agent): missing figure; s1: no claim was proposed"


def test_adaptive_refuses_when_evidence_is_missing_strong_and_weak() -> None:
    # Strong refusal before publication date: spends 0 rollout calls.
    strong, llm_strong = adaptive_guided([SLOTS_GROWTH])
    res_strong = strong.run(QUESTION, "a-strong", tau=BEFORE_PUBLICATION)
    assert res_strong.verified is False
    assert res_strong.num_steps == 1
    assert len(llm_strong.prompts) == 1
    assert actions(res_strong) == [
        "refused (strong): s1: no document for this slot is available at the question date; "
        "s2: no document for this slot is available at the question date"
    ]

    # Weak refusal when strong_refusal is off and no valid evidence can be proposed.
    weak, _ = adaptive_guided([SLOTS_ONE], strong_refusal=False)
    res_weak = weak.run(QUESTION, "a-weak", tau=BEFORE_PUBLICATION)
    assert res_weak.verified is False
    assert res_weak.num_steps == 19  # 1 slot call + at most 18 rollout calls
    assert actions(res_weak)[-1] == "refused (weak): s1: no claim was proposed"


def test_adaptive_slot_retry_keeps_full_18_call_rollout_budget_and_never_exceeds_cap() -> None:
    bad_slots = {"slots": [{**S1, "ticker": "QQQ"}]}
    # Slot decomposition takes 2 calls (1 retry); rollout gets full B = 18 calls -> total 20.
    pipeline, llm = adaptive_guided([bad_slots, SLOTS_ONE])

    result = pipeline.run(QUESTION, "a-retry-cap", tau=TAU)

    assert result.verified is False
    assert result.num_steps == 20  # 2 slot calls + 18 rollout calls
    assert len(llm.prompts) == 20
    # Rollout step costs sum to exactly 18 and step count <= 18.
    rollout_steps = [step for step in result.steps if "policy adaptive(" in step.action_taken]
    assert 1 <= len(rollout_steps) <= 18
    total_cost = sum(int(step.action_taken.split("cost=")[1].split()[0]) for step in rollout_steps)
    assert total_cost == 18
    assert rollout_steps[-1].action_taken.split("b=")[1].split()[0].endswith("->0")
    assert actions(result)[-1] == "refused (weak): s1: no claim was proposed"


def test_adaptive_handles_six_lookup_slots_within_18_calls() -> None:
    slots_six = _n_lookup_slots(6, with_derived=True)
    # 1 SEARCH + 6 PROPOSE = 7 actions (> T6/N3's 6-step cap), easily within B = 18 calls.
    replies: list[dict[str, Any]] = [slots_six, SEARCH, SEARCH]
    for idx in range(1, 7):
        replies.extend([propose(f"s{idx}", 680, "P1"), SEARCH])
    pipeline, _ = adaptive_guided(replies)

    result = pipeline.run(QUESTION, "a-six-slots", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(6 * 680.0)
    assert result.num_steps <= 19  # 1 slot + 7 * 2 = 15 calls


def test_adaptive_requires_vg_rag_and_rule_verifier_only() -> None:
    with pytest.raises(ValueError, match="deterministic rule verifier"):
        SelfEvalSearchPipeline(ScriptedLLM([]), in_memory, config=vg_rag_adaptive_config())

    with pytest.raises(ValueError, match="stop_at_phi"):
        ReActPipeline(
            ScriptedLLM([]),
            in_memory,
            config=AgentConfig(adaptive_candidates=True, call_budget=18),
        )

    def custom_judge(claim: Claim, slot: Slot, page: SourcePage | None, tau: date | None) -> ClaimVerdict:
        return ClaimVerdict(checks={name: True for name in ("time", "quote", "num", "ent", "per", "scope")})

    with pytest.raises(ValueError, match="deterministic rule verifier"):
        VerifierGuidedPipeline.__base__(
            ScriptedLLM([]), in_memory, config=vg_rag_adaptive_config(), judge=custom_judge
        )

    with pytest.raises(ValueError, match="call_budget"):
        VerifierGuidedPipeline(
            ScriptedLLM([]),
            in_memory,
            config=vg_rag_adaptive_config(call_budget=-1),
        )


def test_self_eval_preserves_judging_every_distinct_propose_candidate() -> None:
    # Existing selection judges every distinct PROPOSE candidate without short-circuiting.
    pipeline, llm = self_eval(
        [
            SLOTS_ONE,
            SEARCH, SEARCH, SEARCH,
            propose("s1", 680, "P1"), propose("s1", 420, "P2", QUOTE_D2), propose("s1", 500, "P1"),
            ACCEPT, WRONG_SCOPE, WRONG_NUMBER,
        ]
    )  # fmt: skip

    result = pipeline.run(QUESTION, "e-preserve-choose", tau=TAU)

    assert result.verified is True
    assert result.final_numeric == pytest.approx(680.0)
    assert sum(JUDGE_QUESTION in prompt for prompt in llm.prompts) == 3
    assert result.steps[2].action_taken.endswith("candidate 1 of 3")


def test_adaptive_preset_is_separate_and_preserves_old_presets_and_defaults() -> None:
    root = find_repo_root()
    settings = load_cli_settings(root)
    presets = settings["presets"]

    assert "vg_rag_adaptive" in presets
    assert "vg_rag_adaptive" not in settings["default_suite"]
    assert presets["vg_rag"]["args"] == ["--mode", "vg_rag", "--numeric-only"]
    assert presets["vg_rag_t9_n2"]["args"] == [
        "--mode", "vg_rag", "--numeric-only", "--max-steps", "9", "--candidates", "2",
    ]
    assert presets["vg_rag_t18_n1"]["args"] == [
        "--mode", "vg_rag", "--numeric-only", "--max-steps", "18", "--candidates", "1",
    ]

    run_name = build_run_name("financebench", "numeric", "vg_rag_adaptive", "qwen3:14b")
    assert run_name == "financebench__numeric__vg_rag_adaptive__qwen3-14b"
    assert run_name != build_run_name("financebench", "numeric", "vg_rag", "qwen3:14b")

    cmd = build_preset_command(
        "vg_rag_adaptive",
        settings=settings,
        repo_root=root,
        dataset="financebench",
        eval_file="data/eval/financebench_numeric.jsonl",
        llm_config="configs/llm_ollama.yaml",
        run_name=run_name,
    )
    assert cmd[1].endswith("08_run_agent.py")
    assert "--mode" in cmd and "vg_rag_adaptive" in cmd
    assert "--numeric-only" in cmd

