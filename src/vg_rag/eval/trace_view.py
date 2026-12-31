"""Short text views of a saved run, for reading what happened on each question.

Every step of a run keeps one log line (`StepTrace.action_taken`), for example
`PROPOSE s1 = 1577 million (P2) -> recorded | phi 0.00 -> 1.00`. The functions here turn
those lines into one short line per question. No model is called.
"""

from __future__ import annotations

import re

from vg_rag.schemas import EvalSample, RAGResult

from .selective import OUTCOME_MARKS, outcome

# The loop's actions and the single letter each one is shown as.
ACTION_MARKS = {
    "SEARCH": "S",
    "OPEN": "O",
    "PROPOSE": "P",
    "CALC": "C",
    "ANSWER": "A",
    "REFUSE": "X",
    "HIREC": "H",
}
_PHI_AFTER = re.compile(r"phi (?:\d+\.\d+ -> )?(\d+\.\d+)")
_END_WORDS = ("answered", "refused")


def step_marks(result: RAGResult) -> str:
    """One mark per action step, in order.

    S search, O open a page, P+ a claim that passed all six checks when it was proposed,
    P- a claim that failed a check then, P a claim that was only recorded (the method does
    not check at that step), C calc, A answer, X the agent's own refusal, ? a step that was
    not a valid action.
    Steps of the pass-based baselines are logged as `PASS n | ...` and shown as T (turn).
    """
    marks = []
    for step in result.steps:
        line = step.action_taken
        word = line.split(" ", 1)[0].rstrip(":") if line else ""
        if word == "SLOTS" or line.startswith(_END_WORDS) or step.query == "vote":
            continue
        if word == "PASS":
            marks.append("T")
        elif word == "PROPOSE":
            checked = "+" if "-> passed" in line else "-" if "-> failed" in line else ""
            marks.append("P" + checked)
        else:
            marks.append(ACTION_MARKS.get(word, "?"))
    return " ".join(marks)


def last_phi(result: RAGResult) -> float | None:
    """The score after the last step that logged one; None for runs that log no score."""
    for step in reversed(result.steps):
        found = _PHI_AFTER.findall(step.action_taken)
        if found:
            return float(found[-1])
    return None


def end_text(result: RAGResult) -> str:
    """How the run ended, as its last step says: `answered` or `refused (kind): reasons`."""
    for step in reversed(result.steps):
        if step.action_taken.startswith(_END_WORDS):
            return step.action_taken
    return ""


def question_line(sample: EvalSample, result: RAGResult) -> str:
    """Everything about one question on one line: outcome, numbers, cost, steps, ending."""
    mark = OUTCOME_MARKS.get(outcome(sample, result) or "", "-")
    gold = " ".join(str(sample.gold_answer).split())[:20]
    answer = " ".join(result.final_answer.split())[:20]
    parts = [f"{sample.sample_id} {mark}", f"gold {gold}", f"ans {answer}", f"calls {result.num_steps}"]
    phi = last_phi(result)
    if phi is not None:
        parts.append(f"phi {phi:.2f}")
    marks = step_marks(result)
    if marks:
        parts.append(marks)
    end = end_text(result)
    if end and end != "answered":
        parts.append(end)
    return " | ".join(parts)


def step_lines(result: RAGResult, limit: int = 220) -> list[str]:
    """The log line of every step of one question, each cut to `limit` characters."""
    return [f"{step.step}. {step.action_taken[:limit]}" for step in result.steps]
