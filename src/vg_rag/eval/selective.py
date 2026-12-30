"""Coverage, accuracy and selective accuracy: the proposal's Cov, Acc and SelAcc.

A method that applies the final check answers only when the verifier passed; any other
run of it counts as a refusal. A method without a final check always answers.
Only questions with a numeric gold answer are counted, as the proposal specifies.
"""

from __future__ import annotations

from typing import Any

from vg_rag.ingestion.loaders import _try_parse_numeric
from vg_rag.schemas import EvalSample, RAGResult

from .metrics import extract_numeric_answer, numerical_match

NO_FINAL_CHECK_MODES = frozenset({"closed_book", "baseline", "multistep"})


def is_answered(result: RAGResult) -> bool:
    """True when the run counts as an answer, False when it counts as a refusal."""
    return result.mode in NO_FINAL_CHECK_MODES or result.verified


def _gold_number(sample: EvalSample) -> float | None:
    """The numeric gold answer of a question, or None when its gold answer is prose."""
    if sample.gold_numeric is not None:
        return sample.gold_numeric
    return _try_parse_numeric(sample.gold_answer)


def outcome(
    sample: EvalSample,
    result: RAGResult,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> str | None:
    """How one run ended on one question: "correct", "wrong" or "refused".

    None when the question has no numeric gold answer, so it is not counted.
    """
    gold_num = _gold_number(sample)
    if gold_num is None:
        return None
    if not is_answered(result):
        return "refused"
    pred_num = result.final_numeric
    if pred_num is None:
        pred_num = extract_numeric_answer(result.final_answer)
    matched = numerical_match(pred_num, gold_num, rel_tol=rel_tol, abs_tol=abs_tol)
    return "correct" if matched else "wrong"


def selective_summary(
    samples: list[EvalSample],
    results: list[RAGResult],
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> dict[str, Any]:
    """Count answered and correct runs over the questions that have a numeric gold answer."""
    sample_map = {s.sample_id: s for s in samples}
    total = 0
    answered = 0
    correct = 0

    for res in results:
        sample = sample_map.get(res.sample_id)
        if sample is None:
            continue
        ended = outcome(sample, res, rel_tol=rel_tol, abs_tol=abs_tol)
        if ended is None:
            continue
        total += 1
        answered += ended != "refused"
        correct += ended == "correct"

    return {
        "mode": results[0].mode if results else None,
        "numeric_questions": total,
        "answered": answered,
        "correct": correct,
        "coverage": (answered / total) if total else None,
        "accuracy": (correct / total) if total else None,
        "selective_accuracy": (correct / answered) if answered else None,
    }


def format_selective_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    """Render one Markdown row per (run name, selective_summary result)."""

    def pct(value: Any) -> str:
        return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "N/A"

    lines = [
        "| Run | Mode | Numeric questions | Answered | Correct | Cov | Acc | SelAcc |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in rows:
        lines.append(
            f"| `{name}` | `{s.get('mode')}` | {s.get('numeric_questions', 0)} | "
            f"{s.get('answered', 0)} | {s.get('correct', 0)} | {pct(s.get('coverage'))} | "
            f"{pct(s.get('accuracy'))} | {pct(s.get('selective_accuracy'))} |"
        )
    return "\n".join(lines) + "\n"


OUTCOME_MARKS = {"correct": "C", "wrong": "W", "refused": "R"}


def format_outcome_matrix(
    samples: list[EvalSample],
    runs: list[tuple[str, list[RAGResult]]],
) -> str:
    """One Markdown row per numeric question, one column per run: C, W, R, or - (not run).

    C: answered and correct. W: answered and wrong. R: refused. The rules are the ones
    `selective_summary` counts with, so the columns add up to its table.
    """
    by_run = [(name, {res.sample_id: res for res in results}) for name, results in runs]
    lines = [
        "| Question | Gold | " + " | ".join(name for name, _ in by_run) + " |",
        "|---|---|" + "|".join(":-:" for _ in by_run) + "|",
    ]
    for sample in samples:
        cells = []
        for _, results in by_run:
            result = results.get(sample.sample_id)
            ended = outcome(sample, result) if result is not None else None
            cells.append(OUTCOME_MARKS.get(ended or "", "-"))
        if all(cell == "-" for cell in cells):
            continue
        gold = " ".join(str(sample.gold_answer).split())[:28]
        lines.append(f"| {sample.sample_id} | {gold} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def format_outcome_line(samples: list[EvalSample], results: list[RAGResult]) -> str:
    """The marks of one run on one line, in the order of the numeric questions of `samples`.

    Same marks as `format_outcome_matrix`: C, W, R, or - when the run has no result for the
    question. Questions with a prose gold answer are skipped. It is short enough to print
    right after a run ends, so each question's outcome is on screen before the next run.
    """
    by_id = {res.sample_id: res for res in results}
    marks = []
    for sample in samples:
        if _gold_number(sample) is None:
            continue
        result = by_id.get(sample.sample_id)
        ended = outcome(sample, result) if result is not None else None
        marks.append(OUTCOME_MARKS.get(ended or "", "-"))
    return " ".join(marks)
