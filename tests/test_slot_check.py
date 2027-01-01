"""Offline tests for the check of the slot step (scripts/14_check_slots.py)."""

from __future__ import annotations

from vg_rag.agent.slots import parse_decomposition
from vg_rag.eval.slot_check import gold_companies, judge, problem_kind, summarise

LABELS = ["Comcast", "Goldman Sachs Group", "State Street"]
CHUNK_COMPANY = {"CMCSA_2015_10K_66": "Comcast", "GS_2014_10K_10": "Goldman Sachs Group"}


def slots_for(company: str):
    reply = {
        "slots": [
            {"id": "s1", "metric": "capital expenditures", "ticker": company, "period": "2015"},
            {"id": "s2", "metric": "customer premise equipment", "ticker": company, "period": "2015"},
            {"id": "s3", "formula": "s2 / s1 * 100", "unit": "%"},
        ],
        "answer": "s3",
    }
    return parse_decomposition(reply, LABELS)


def test_gold_companies_come_from_the_gold_evidence_chunks() -> None:
    assert gold_companies(["CMCSA_2015_10K_66"], CHUNK_COMPANY) == {"Comcast"}
    assert gold_companies(["NOT_IN_CORPUS_1"], CHUNK_COMPANY) == set()


def test_slots_that_name_the_gold_company_are_right() -> None:
    decomposition, problems = slots_for("comcast")  # the program restores the label's spelling
    assert problems == []
    verdict = judge(decomposition, {"Comcast"})
    assert verdict["status"] == "right_company"
    assert (verdict["slots"], verdict["lookup_slots"], verdict["derived_slots"]) == (3, 2, 1)
    assert verdict["companies"] == ["Comcast"] and verdict["periods"] == ["2015"]


def test_slots_that_name_another_company_are_wrong() -> None:
    decomposition, _ = slots_for("State Street")
    assert judge(decomposition, {"Comcast"})["status"] == "wrong_company"


def test_a_rejected_reply_gives_no_slots_and_a_question_without_gold_is_unknown() -> None:
    decomposition, problems = slots_for("CMCSA")  # a ticker is not one of the labels
    assert decomposition is None
    assert problem_kind(problems[0]) == "company not in the list"
    assert judge(None, {"Comcast"})["status"] == "no_slots"
    decomposition, _ = slots_for("Comcast")
    assert judge(decomposition, set())["status"] == "unknown"


def test_summary_counts_statuses_second_calls_and_rejection_reasons() -> None:
    rows = [
        {"status": "right_company", "slots": 3, "derived_slots": 1, "calls": 1, "problems": []},
        {"status": "right_company", "slots": 1, "derived_slots": 0, "calls": 2,
         "problems": ["s1: period None has no year"]},
        {"status": "wrong_company", "slots": 2, "derived_slots": 0, "calls": 1, "problems": []},
        {"status": "no_slots", "slots": 0, "derived_slots": 0, "calls": 2,
         "problems": ["s1: ticker 'CMCSA' is not in the list of companies"] * 2},
    ]
    summary = summarise(rows)
    assert (summary["questions"], summary["right_company"], summary["wrong_company"], summary["no_slots"]) == (4, 2, 1, 1)
    assert (summary["needed_second_call"], summary["mean_slots"], summary["with_derived_slot"]) == (1, 2.0, 1)
    assert summary["rejection_reasons"] == {"company not in the list": 2, "period without a year": 1}
