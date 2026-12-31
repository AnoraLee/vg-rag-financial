"""Offline unit tests for the HiREC baseline (Hierarchical Retrieval + Evidence Curation)."""

from __future__ import annotations

from datetime import date
from typing import Any

from vg_rag.agent import HiRECConfig, HiRECPipeline, InMemoryEnvironment
from vg_rag.agent.hirec import rank_target_documents
from vg_rag.eval.trace_view import step_marks
from vg_rag.verifier.claim_checks import SourcePage

TAU = date(2024, 3, 15)

D_ABC_2023 = SourcePage(
    doc_id="abc_2023_cons",
    page=12,
    text="Đơn vị tính: tỷ đồng\nLợi nhuận sau thuế 680",
    ticker="ABC",
    period="2023",
    scope="hợp nhất",
    published_on=date(2024, 3, 10),
    source_id="c_abc_2023",
)
D_ABC_2022 = SourcePage(
    doc_id="abc_2022_cons",
    page=11,
    text="Đơn vị tính: tỷ đồng\nLợi nhuận sau thuế 500",
    ticker="ABC",
    period="2022",
    scope="hợp nhất",
    published_on=date(2023, 3, 10),
    source_id="c_abc_2022",
)
D_XYZ_2023 = SourcePage(
    doc_id="xyz_2023_cons",
    page=12,
    text="Đơn vị tính: tỷ đồng\nLợi nhuận sau thuế 999",
    ticker="XYZ",
    period="2023",
    scope="hợp nhất",
    published_on=date(2024, 3, 10),
    source_id="c_xyz_2023",
)
D_ABC_FUTURE = SourcePage(
    doc_id="abc_2023_restated",
    page=12,
    text="Đơn vị tính: tỷ đồng\nLợi nhuận sau thuế 650",
    ticker="ABC",
    period="2023",
    scope="hợp nhất",
    published_on=date(2024, 4, 20),
    source_id="c_abc_future",
)


class _ScriptedLLM:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []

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
        self.prompts.append(user_prompt)
        return self._replies.pop(0) if self._replies else {}


def test_rank_target_documents_isolates_company_and_period() -> None:
    docs = [D_XYZ_2023, D_ABC_2022, D_ABC_2023]
    ranked = rank_target_documents(
        "Lợi nhuận sau thuế năm 2023 của ABC",
        docs,
        max_docs=1,
    )
    assert len(ranked) == 1
    assert ranked[0].doc_id == "abc_2023_cons"


def test_document_summaries_respect_point_in_time_lock() -> None:
    env = InMemoryEnvironment([D_ABC_2023, D_ABC_FUTURE], tau=TAU)
    doc_ids = {page.doc_id for page in env.document_summaries()}
    assert "abc_2023_cons" in doc_ids
    assert "abc_2023_restated" not in doc_ids


def test_hirec_iterative_complementary_query_solves_multihop_growth() -> None:
    llm = _ScriptedLLM(
        [
            # 1. Slot decomposition
            {
                "slots": [
                    {
                        "id": "s1",
                        "metric": "lợi nhuận sau thuế",
                        "ticker": "ABC",
                        "period": "2023",
                        "scope": "consolidated",
                    },
                    {
                        "id": "s2",
                        "metric": "lợi nhuận sau thuế",
                        "ticker": "ABC",
                        "period": "2022",
                        "scope": "consolidated",
                    },
                    {
                        "id": "s3",
                        "metric": "tăng trưởng",
                        "operands": ["s1", "s2"],
                        "formula": "(s1 - s2) / abs(s2) * 100",
                    },
                ],
                "answer_slot": "s3",
            },
            # 2. Curation round 1: keeps P1 (2023), notes 2022 is missing -> complementary query
            {
                "keep_pages": ["P1"],
                "answerable": False,
                "complementary_query": "Lợi nhuận sau thuế năm 2022 của ABC",
                "ticker": "ABC",
                "period": "2022",
                "scope": "consolidated",
            },
            # 3. Curation round 2: keeps both P1 and P2, marks answerable
            {
                "keep_pages": ["P1", "P2"],
                "answerable": True,
            },
            # 4. Final claim generation over curated pages P1 and P2
            {
                "claims": [
                    {
                        "slot": "s1",
                        "value": 680,
                        "unit": "tỷ đồng",
                        "quote": "Lợi nhuận sau thuế 680",
                        "page": "P1",
                    },
                    {
                        "slot": "s2",
                        "value": 500,
                        "unit": "tỷ đồng",
                        "quote": "Lợi nhuận sau thuế 500",
                        "page": "P2",
                    },
                ]
            },
        ]
    )

    pipeline = HiRECPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment(
            [D_XYZ_2023, D_ABC_2023, D_ABC_2022, D_ABC_FUTURE], tau=tau, top_k=2
        ),
        config=HiRECConfig(max_docs=1),
    )
    res = pipeline.run(
        "Lợi nhuận sau thuế năm 2023 của ABC tăng bao nhiêu phần trăm so với 2022?",
        sample_id="q_growth",
        tau=TAU,
    )

    assert res.verified is True
    assert res.final_numeric == 36.0
    assert res.num_steps == 4  # 1 decompose + 2 curation rounds + 1 generation
    assert step_marks(res) == "H H T"


def test_hirec_never_sees_rule_verifier_feedback_during_curation() -> None:
    llm = _ScriptedLLM(
        [
            {
                "slots": [
                    {
                        "id": "s1",
                        "metric": "lợi nhuận sau thuế",
                        "ticker": "ABC",
                        "period": "2023",
                        "scope": "consolidated",
                    }
                ],
                "answer_slot": "s1",
            },
            {"keep_pages": ["P1"], "answerable": True},
            {
                "claims": [
                    {
                        "slot": "s1",
                        "value": 680,
                        "unit": "tỷ đồng",
                        "quote": "Lợi nhuận sau thuế 680",
                        "page": "P1",
                    }
                ]
            },
        ]
    )
    pipeline = HiRECPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment([D_ABC_2023], tau=tau),
    )
    res = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", tau=TAU)
    assert res.verified is True
    # Curation prompt (second call) must not contain rule-verifier feedback blocks.
    assert "Verifier feedback" not in llm.prompts[1]


def test_hirec_respects_matched_call_budget() -> None:
    # Even if LLM keeps saying answerable=False with distinct queries, total calls stay <= 1 + budget.
    curation_loops = [
        {
            "keep_pages": ["P1"],
            "answerable": False,
            "complementary_query": f"Lợi nhuận ABC lần tìm {i}",
        }
        for i in range(1, 20)
    ]
    llm = _ScriptedLLM(
        [
            {
                "slots": [
                    {
                        "id": "s1",
                        "metric": "lợi nhuận sau thuế",
                        "ticker": "ABC",
                        "period": "2023",
                        "scope": "consolidated",
                    }
                ],
                "answer_slot": "s1",
            },
            *curation_loops,
        ]
    )
    pipeline = HiRECPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment([D_ABC_2023], tau=tau),
        config=HiRECConfig(call_budget=5, max_iterations=10),
    )
    res = pipeline.run("Lợi nhuận sau thuế 2023 của ABC?", tau=TAU)
    assert res.num_steps <= 1 + 5
