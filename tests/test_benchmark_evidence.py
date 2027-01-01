import runpy
from pathlib import Path
from unittest.mock import Mock

from vg_rag.agent.environment import RetrieverEnvironment, page_from_chunk
from vg_rag.agent.loop import Episode
from vg_rag.agent.slots import Decomposition
from vg_rag.schemas import RetrievedChunk
from vg_rag.verifier.claim_checks import Claim, Slot, verify_claim

PREPARE = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/16_prepare_benchmark.py")
)


def environment(chunks, scope):
    retriever = Mock()
    retriever.retrieve.return_value = [RetrievedChunk(chunk=c, score=1) for c in chunks]
    pages = [page_from_chunk(c, number_locale="en", default_scope=scope) for c in chunks]
    return RetrieverEnvironment(
        retriever, [], number_locale="en", default_scope=scope, index_pages=pages
    )


def test_finqa_claim_reopens_the_selected_row_after_another_hit_on_the_same_page():
    row = {
        "id": "EX/2020/page_1.pdf-1",
        "table": [["Metric", "2020"], ["Sales", "42"]],
        "pre_text": [],
        "post_text": ["Costs were 12."],
        "qa": {
            "question": "What were sales?",
            "answer": "42",
            "exe_ans": 42,
            "gold_inds": {"table_1": ""},
        },
    }
    samples, chunks = PREPARE["build_finqa"]([row])
    env = environment(chunks, "consolidated")
    slot = Slot(slot_id="s1", ticker="EX", period="2020")
    episode = Episode(Decomposition(slots=[slot], answer_slot="s1"), env)
    pages = env.search("sales")
    assert [episode.ref(p) for p in pages] == ["P1", "P2", "P3"]
    page = episode.page_of("P2")
    reopened = env.open(page.doc_id, page.page)
    assert reopened.source_id == samples[0].gold_evidence_ids[0]
    claim = Claim(slot_id="s1", value=42, quote="Sales | 42", doc_id=page.doc_id, page=page.page)
    assert verify_claim(claim, slot, reopened, None).passed


def test_tatqa_excerpt_id_does_not_establish_company_or_reporting_scope():
    row = {
        "table": {"uid": "excerpt", "table": [["Year", "Sales"], ["2020", "42"]]},
        "paragraphs": [],
        "questions": [
            {
                "uid": "q",
                "question": "Sales?",
                "answer_type": "arithmetic",
                "answer": 42,
                "mappings": [{"table": [1, 1]}],
                "scale": "",
                "rel_paragraphs": [],
            }
        ],
    }
    samples, chunks = PREPARE["build_tatqa"]([row])
    env = environment(chunks, None)
    slot = Slot(slot_id="s1", ticker="EX", period="2020")
    assert env.index(slot) == []
    (page,) = env.search("sales")
    assert page.source_id == samples[0].gold_evidence_ids[0]
    claim = Claim(slot_id="s1", value=42, quote="2020 | 42", doc_id=page.doc_id, page=page.page)
    assert verify_claim(claim, slot, env.open(page.doc_id, page.page), None).failed == [
        "ent",
        "scope",
    ]
