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
        gold_num = sample.gold_numeric
        if gold_num is None:
            gold_num = _try_parse_numeric(sample.gold_answer)
        if gold_num is None:
            continue

        total += 1
        if not is_answered(res):
            continue
        answered += 1

        pred_num = res.final_numeric
        if pred_num is None:
            pred_num = extract_numeric_answer(res.final_answer)
        if numerical_match(pred_num, gold_num, rel_tol=rel_tol, abs_tol=abs_tol):
            correct += 1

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
