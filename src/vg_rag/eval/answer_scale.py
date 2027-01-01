"""Name the kind of miss of every answer a run got wrong or refused. No score changes.

The scorer compares bare numbers (`numerical_match`). LOFin writes 28 of the 50 answers of
the fixed set as percentages, stored as 52.6 for "52.6%", so a run that answers 0.526 is
marked wrong although it read the right figures. A run that refuses may also have held the
right number. This module only sorts those cases, so that a results table can be read
correctly:

  opposite sign            -22 for 22
  fraction for a percent   0.526 for 52.6
  percent for a fraction   13.1 for 0.131
  thousand / million ...   the number at another unit scale
  other number             none of the above
  no number                the run gave no number at all
"""

from __future__ import annotations

import math
from typing import Any

from vg_rag.ingestion.loaders import _try_parse_numeric
from vg_rag.schemas import EvalSample, RAGResult

from .metrics import extract_numeric_answer, numerical_match
from .selective import is_answered

# (kind, factor): the prediction times the factor equals the gold number.
SCALES: tuple[tuple[str, float], ...] = (
    ("fraction for a percent", 100.0),
    ("percent for a fraction", 0.01),
    ("thousand times too small", 1_000.0),
    ("thousand times too large", 0.001),
    ("million times too small", 1_000_000.0),
    ("million times too large", 0.000_001),
)
PERCENT_KINDS = frozenset({"fraction for a percent", "percent for a fraction"})
RIGHT = "right number"


def miss_kind(pred: float | None, gold: float, rel_tol: float = 0.02) -> str:
    """The kind of miss of a prediction that does not match the gold number.

    Only the relative tolerance is used here. The scorer's absolute tolerance of 0.05 would
    call 10 a "percent for a fraction" of 0.131, because 0.10 is within 0.05 of 0.131.
    """
    if pred is None:
        return "no number"
    if gold != 0 and math.isclose(-pred, gold, rel_tol=rel_tol):
        return "opposite sign"
    for kind, factor in SCALES:
        if gold != 0 and math.isclose(pred * factor, gold, rel_tol=rel_tol):
            return kind
    return "other number"


def describe(
    sample: EvalSample,
    result: RAGResult,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> dict[str, str] | None:
    """How one run ended on one question and what its number was.

    `outcome` is the scorer's verdict (correct, wrong, refused). `number` is "right number"
    when the number matches the gold answer by the scorer's own rule, else the kind of miss.
    None when the question has no numeric gold answer.
    """
    gold = sample.gold_numeric
    if gold is None:
        gold = _try_parse_numeric(sample.gold_answer)
    if gold is None:
        return None
    pred = result.final_numeric
    if pred is None:
        pred = extract_numeric_answer(result.final_answer)
    matched = numerical_match(pred, gold, rel_tol=rel_tol, abs_tol=abs_tol)
    if not is_answered(result):
        outcome = "refused"
    else:
        outcome = "correct" if matched else "wrong"
    number = RIGHT if matched else miss_kind(pred, gold, rel_tol=rel_tol)
    return {"sample_id": sample.sample_id, "outcome": outcome, "number": number}


def summarise(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Count the outcomes and, inside wrong and refused, the kinds of miss."""

    def kinds(outcome: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows:
            if row["outcome"] == outcome:
                counts[row["number"]] = counts.get(row["number"], 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    wrong = kinds("wrong")
    refused = kinds("refused")
    correct = sum(row["outcome"] == "correct" for row in rows)
    return {
        "questions": len(rows),
        "correct": correct,
        "wrong": sum(wrong.values()),
        "refused": sum(refused.values()),
        "wrong_by_kind": wrong,
        "refused_by_kind": refused,
        # Diagnostics, not scores: what the count of correct answers would be under two
        # other readings of the same run.
        "right_number_also_when_refused": correct + refused.get(RIGHT, 0),
        "wrong_only_by_percent_or_fraction": sum(wrong.get(kind, 0) for kind in PERCENT_KINDS),
    }


def describe_run(samples: list[EvalSample], results: list[RAGResult]) -> list[dict[str, str]]:
    """One row per question of the run that has a numeric gold answer, in run order."""
    by_id = {sample.sample_id: sample for sample in samples}
    rows: list[dict[str, str]] = []
    for result in results:
        sample = by_id.get(result.sample_id)
        if sample is None:
            continue
        row = describe(sample, result)
        if row is not None:
            rows.append(row)
    return rows
