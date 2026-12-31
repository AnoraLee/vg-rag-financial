"""The claim-writing prompt of HiREC ends with the same reply shape as the turn-based methods.

HiREC builds its own prompt from READ_HELP of `vg_rag.agent.turns`. Since READ_HELP holds only
the claim rules, the prompt must add the reply shape itself, one line per slot without a figure.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from vg_rag.agent import HiRECConfig, HiRECPipeline, InMemoryEnvironment
from vg_rag.verifier.claim_checks import SourcePage

TAU = date(2024, 3, 15)


def page(doc_id: str, period: str, profit: int, published: date) -> SourcePage:
    return SourcePage(
        doc_id=doc_id,
        page=12,
        text=f"Đơn vị tính: tỷ đồng\nLợi nhuận sau thuế {profit}",
        ticker="ABC",
        period=period,
        scope="hợp nhất",
        published_on=published,
        source_id=f"c_{doc_id}",
    )


class ScriptedLLM:
    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def generate(self, user_prompt: str, *args: Any, **kwargs: Any) -> str:
        return str(self.generate_json(user_prompt))

    def generate_json(self, user_prompt: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.prompts.append(user_prompt)
        return self.replies.pop(0) if self.replies else {}


def lookup(slot_id: str, period: str) -> dict[str, str]:
    return {
        "id": slot_id,
        "metric": "lợi nhuận sau thuế",
        "ticker": "ABC",
        "period": period,
        "scope": "consolidated",
    }


def test_the_claim_prompt_of_hirec_lists_one_claim_line_for_every_lookup_slot() -> None:
    growth = {"id": "s3", "formula": "(s1 - s2) / abs(s2) * 100"}
    llm = ScriptedLLM(
        [
            {"slots": [lookup("s1", "2023"), lookup("s2", "2022"), growth], "answer": "s3"},
            {"keep_pages": ["P1", "P2"], "answerable": True},
            {"claims": []},
        ]
    )
    pages = [
        page("abc_2023", "2023", 680, date(2024, 3, 10)),
        page("abc_2022", "2022", 500, date(2023, 3, 10)),
    ]
    pipeline = HiRECPipeline(
        llm=llm,
        environment_factory=lambda tau: InMemoryEnvironment(pages, tau=tau, top_k=2),
        config=HiRECConfig(max_docs=2),
    )

    pipeline.run("Lợi nhuận sau thuế năm 2023 của ABC tăng bao nhiêu so với 2022?", "q", tau=TAU)

    prompt = llm.prompts[-1]
    assert "How to write a claim:" in prompt
    assert prompt.count('{"claims": [') == 1
    shape = prompt.split('{"claims": [')[1]
    assert '{"slot": "s1", "value": <number>' in shape
    assert '{"slot": "s2", "value": <number>' in shape
    assert '"slot": "s3"' not in shape
