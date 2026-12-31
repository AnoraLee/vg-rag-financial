"""Does the first step of the slot-based methods work on a question set?

Every slot-based method starts the same way: one model call splits the question into slots,
and each lookup slot names its company with a label taken from the corpus. The search then
only looks at pages of that company. If the label is wrong, no later step can reach the right
document, whatever the method is.

This check runs only that first step and compares the company of the lookup slots with the
company of the question's gold evidence. It needs the model but no index, so it is cheap to
run before a full experiment.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from vg_rag.agent.slots import Decomposition

# The program's own reasons for rejecting a reply, grouped by the phrase each one contains.
PROBLEM_KINDS = (
    ("is not in the list of companies", "company not in the list"),
    ("ticker is missing", "company missing"),
    ("has no year", "period without a year"),
    ("metric is missing", "metric missing"),
    ("formula", "formula"),
    ('"answer"', "answer slot"),
    ('"slots" must be', "no slots in the reply"),
    ("slots are allowed", "too many slots"),
    ("slot id", "slot id"),
    ("scope must be", "scope"),
    ("at least one lookup slot", "no lookup slot"),
)


def problem_kind(problem: str) -> str:
    for phrase, kind in PROBLEM_KINDS:
        if phrase in problem:
            return kind
    return "other"


def gold_companies(evidence_ids: Iterable[str], chunk_company: Mapping[str, str]) -> set[str]:
    """The company labels of a question's gold evidence chunks."""
    return {chunk_company[chunk_id] for chunk_id in evidence_ids if chunk_company.get(chunk_id)}


def judge(decomposition: Decomposition | None, gold: set[str]) -> dict[str, Any]:
    """Compare the slots of one question with the companies of its gold evidence.

    status:
      no_slots       the program rejected every reply, so the method would refuse at once;
      right_company  every lookup slot names a company of the gold evidence;
      wrong_company  at least one lookup slot names another company;
      unknown        the question has no gold evidence in the corpus to compare with.
    """
    if decomposition is None:
        return {"status": "no_slots", "slots": 0, "lookup_slots": 0, "derived_slots": 0,
                "companies": [], "periods": [], "answer_repaired": False}
    lookups = [slot for slot in decomposition.slots if not slot.is_derived]
    companies = sorted({slot.ticker for slot in lookups})
    if not gold:
        status = "unknown"
    elif companies and set(companies) <= gold:
        status = "right_company"
    else:
        status = "wrong_company"
    return {
        "status": status,
        "slots": len(decomposition.slots),
        "lookup_slots": len(lookups),
        "derived_slots": len(decomposition.slots) - len(lookups),
        "companies": companies,
        "periods": sorted({slot.period or "" for slot in lookups}),
        "answer_repaired": decomposition.answer_repaired,
    }


def summarise(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Counts over the questions: the status of each, the calls used, why replies were rejected."""
    rows = list(rows)
    status = Counter(row["status"] for row in rows)
    kinds = Counter(problem_kind(problem) for row in rows for problem in row.get("problems", []))
    with_slots = [row for row in rows if row["status"] != "no_slots"]
    return {
        "questions": len(rows),
        "right_company": status["right_company"],
        "wrong_company": status["wrong_company"],
        "no_slots": status["no_slots"],
        "unknown": status["unknown"],
        "needed_second_call": sum(1 for row in with_slots if row.get("calls", 1) > 1),
        "mean_slots": round(sum(row["slots"] for row in with_slots) / len(with_slots), 2) if with_slots else 0.0,
        "with_derived_slot": sum(1 for row in with_slots if row["derived_slots"]),
        "answer_id_set_by_program": sum(1 for row in with_slots if row.get("answer_repaired")),
        "rejection_reasons": dict(kinds.most_common()),
    }
