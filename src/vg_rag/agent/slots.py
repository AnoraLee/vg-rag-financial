"""Turning a question into slots: one LLM call, then a program checks the result.

A slot is one figure the question needs. A lookup slot is (metric, ticker, period, scope)
and is read from a report. A derived slot is a formula over other slots and is computed
by the program, never by the model. If the model's output does not pass the checks after
two tries, the system refuses instead of guessing what the question means. One thing the
program settles itself: when the model names an answer id that is not in its list and the
list has exactly one final figure, that figure is the answer.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.verifier.calculator import UnsafeExpressionError, safe_eval_expression
from vg_rag.verifier.claim_checks import Slot, parse_period, scope_key

MAX_SLOTS = 10
MAX_TICKERS_IN_PROMPT = 150
FORMULA_FUNCTIONS = {"abs", "round", "min", "max"}

_ID_RE = re.compile(r"[A-Za-z]\w{0,7}")
_NAME_RE = re.compile(r"[A-Za-z_]\w*")

DECOMPOSE_SYSTEM = (
    "You turn a question about company financial reports into the list of figures needed "
    "to answer it. Respond ONLY with a valid JSON object."
)


class Decomposition(BaseModel):
    """The slots of a question and which of them is the final answer."""

    slots: list[Slot]
    answer_slot: str
    # True when the model named an id that is not in its list and the program took the one
    # final figure of the list instead (see `final_figures`).
    answer_repaired: bool = False

    def by_id(self) -> dict[str, Slot]:
        return {slot.slot_id: slot for slot in self.slots}


def final_figures(slots: dict[str, Slot]) -> list[str]:
    """The ids that no formula of the list uses: the figures nothing else is computed from."""
    used = {operand for slot in slots.values() for operand in slot.operands}
    return [slot_id for slot_id in slots if slot_id not in used]


def label_key(label: str) -> str:
    """Compare names without case, spaces or punctuation: "Activision Blizzard" = "ACTIVISIONBLIZZARD"."""
    return re.sub(r"[^0-9a-z]", "", label.casefold())


# Three worked examples: a figure read straight from a report, a ratio that needs a formula,
# and a change between two years. The third was added after qwen3:4b, given only the first
# two, listed the two yearly figures of a growth-rate question and wrote no formula.
# The company in them is invented, so an answer copied from an example fails the ticker check.
EXAMPLES = (
    "Example 1. Question: What is the FY2022 revenue of ABC, in USD millions?",
    '{"slots": [{"id": "s1", "metric": "revenue", "ticker": "ABC", "period": "2022", '
    '"scope": "consolidated", "unit": "USD millions"}], "answer": "s1"}',
    "",
    "Example 2. Question: What is the FY2021 return on average assets of ABC? It is defined "
    "as FY2021 net income / (average total assets between FY2020 and FY2021).",
    '{"slots": [{"id": "s1", "metric": "net income", "ticker": "ABC", "period": "2021", '
    '"scope": "consolidated", "unit": null}, '
    '{"id": "s2", "metric": "total assets", "ticker": "ABC", "period": "2020", '
    '"scope": "consolidated", "unit": null}, '
    '{"id": "s3", "metric": "total assets", "ticker": "ABC", "period": "2021", '
    '"scope": "consolidated", "unit": null}, '
    '{"id": "s4", "formula": "s1 / ((s2 + s3) / 2)", "unit": null}], "answer": "s4"}',
    "",
    "Example 3. Question: By what percentage did the operating income of ABC change from "
    "FY2021 to FY2022?",
    '{"slots": [{"id": "s1", "metric": "operating income", "ticker": "ABC", "period": "2021", '
    '"scope": "consolidated", "unit": null}, '
    '{"id": "s2", "metric": "operating income", "ticker": "ABC", "period": "2022", '
    '"scope": "consolidated", "unit": null}, '
    '{"id": "s3", "formula": "(s2 - s1) / s1 * 100", "unit": "%"}], "answer": "s3"}',
)


def build_decompose_prompt(
    question: str,
    tickers: list[str],
    problems: list[str] | None = None,
) -> str:
    lines = [
        "List every figure needed to answer a question about company financial reports.",
        '- A lookup figure is one number read from a report: give "metric", "ticker", "period", '
        '"scope", "unit".',
        '- A derived figure is computed from other figures: give "formula" and "unit".',
        "",
        "Rules:",
    ]
    if tickers and len(tickers) <= MAX_TICKERS_IN_PROMPT:
        lines.append(f'- "ticker" must be exactly one of: {", ".join(tickers)}')
    lines += [
        '- "period" is a fiscal year such as "2023", or a quarter such as "Q2 2024". A lookup '
        "figure has one period: a number needed for two years is two lookup figures.",
        '- "scope" is "consolidated", or "separate" when the question asks for the parent company alone.',
        '- "unit" is the unit the question wants the figure in (for example "USD millions", '
        '"tỷ đồng" or "%"), or null when it names none.',
        "- A formula uses only ids from your own list (s1, s2, ...), numbers, + - * / ( ) and "
        "abs(). Never write a metric name in a formula: list that metric as a lookup figure "
        "and use its id.",
        "- For a percentage, multiply by 100 in the formula.",
        f"- List at most {MAX_SLOTS} figures.",
        '- "answer" is the id of the figure the question finally asks for. It must be in your list.',
        "",
        *EXAMPLES,
        "",
        f"Question: {question}",
        "Return a single JSON object of the same shape as the examples.",
    ]
    if problems:
        lines += ["", "Your previous output was rejected:"] + [f"- {item}" for item in problems]
    return "\n".join(lines)


def _text(item: dict[str, Any], key: str) -> str | None:
    value = item.get(key)
    if value is None or str(value).strip().lower() in {"", "null", "none"}:
        return None
    return str(value).strip()


def evaluate_formula(formula: str, values: dict[str, float]) -> float | None:
    """Compute a derived slot: put the operand values into the formula and evaluate it safely."""
    expression = formula
    for name in sorted(values, key=len, reverse=True):
        expression = re.sub(rf"\b{re.escape(name)}\b", f"({values[name]!r})", expression)
    try:
        return safe_eval_expression(expression)
    except ZeroDivisionError:
        return None
    except (UnsafeExpressionError, ValueError, TypeError, OverflowError):
        return None


def _has_cycle(slot_id: str, slots: dict[str, Slot], path: frozenset[str] = frozenset()) -> bool:
    if slot_id in path:
        return True
    slot = slots.get(slot_id)
    if slot is None:
        return False
    return any(_has_cycle(op, slots, path | {slot_id}) for op in slot.operands)


def parse_decomposition(
    payload: dict[str, Any],
    tickers: list[str],
) -> tuple[Decomposition | None, list[str]]:
    """Check the model's output by program. Returns (decomposition, problems)."""
    problems: list[str] = []
    raw_slots = payload.get("slots")
    if not isinstance(raw_slots, list) or not raw_slots:
        return None, ['"slots" must be a non-empty list']
    if len(raw_slots) > MAX_SLOTS:
        problems.append(f"at most {MAX_SLOTS} slots are allowed")

    catalogue = {label_key(ticker): ticker for ticker in tickers}
    slots: dict[str, Slot] = {}
    for item in raw_slots[:MAX_SLOTS]:
        if not isinstance(item, dict):
            problems.append("every slot must be a JSON object")
            continue
        slot_id = _text(item, "id") or ""
        if not _ID_RE.fullmatch(slot_id) or slot_id in slots:
            problems.append(f"slot id {slot_id!r} is missing, malformed or repeated")
            continue

        formula = _text(item, "formula")
        if formula:
            operands = [n for n in dict.fromkeys(_NAME_RE.findall(formula)) if n not in FORMULA_FUNCTIONS]
            slots[slot_id] = Slot(
                slot_id=slot_id, unit=_text(item, "unit"), operands=operands, formula=formula
            )
            continue

        metric, ticker, period = _text(item, "metric"), _text(item, "ticker"), _text(item, "period")
        scope = scope_key(_text(item, "scope") or "consolidated")
        if not metric:
            problems.append(f"{slot_id}: metric is missing")
        if not ticker:
            problems.append(f"{slot_id}: ticker is missing")
        elif catalogue and label_key(ticker) not in catalogue:
            problems.append(f"{slot_id}: ticker {ticker!r} is not in the list of companies")
        if parse_period(period)[0] is None:
            problems.append(f"{slot_id}: period {period!r} has no year")
        if scope not in {"consolidated", "separate"}:
            problems.append(f'{slot_id}: scope must be "consolidated" or "separate"')
        slots[slot_id] = Slot(
            slot_id=slot_id,
            metric=metric or "",
            ticker=catalogue.get(label_key(ticker or ""), ticker or ""),
            period=period,
            scope=scope or "consolidated",
            unit=_text(item, "unit"),
        )

    for slot in slots.values():
        if not slot.is_derived:
            continue
        unknown = [op for op in slot.operands if op not in slots]
        if unknown:
            problems.append(
                f"{slot.slot_id}: formula uses undeclared ids {unknown}; list each of them "
                "as a lookup figure, or use ids that are in your list"
            )
        elif _has_cycle(slot.slot_id, slots):
            problems.append(f"{slot.slot_id}: formula refers back to itself")
        else:
            probe = {op: float(index + 2) for index, op in enumerate(slot.operands)}
            if evaluate_formula(slot.formula or "", probe) is None:
                problems.append(f"{slot.slot_id}: formula {slot.formula!r} cannot be evaluated")

    if slots and not any(not slot.is_derived for slot in slots.values()):
        problems.append("at least one lookup slot is needed")

    answer = _text(payload, "answer") or (list(slots)[-1] if slots else "")
    answer_repaired = False
    if slots and answer not in slots:
        # The model often copies the answer id of the worked example ("s4") into a list that
        # has fewer figures. When exactly one figure of the list feeds no formula, that figure
        # is the final one and the program takes it. With several such figures the question's
        # final figure is not determined, and the reply is rejected as before.
        final = final_figures(slots)
        if len(final) == 1:
            answer, answer_repaired = final[0], True
        else:
            # Seen with qwen3:4b: two lookup figures, no formula, and the example's "s4" as
            # the answer. The message names the missing step and the id to give it.
            new_id = next(f"s{n}" for n in range(1, MAX_SLOTS + 2) if f"s{n}" not in slots)
            problems.append(
                f'"answer" {answer!r} is not a declared slot id: your list only has '
                f'{", ".join(slots)}. If the question asks for a figure computed from them '
                '(a change, a growth rate, a ratio, a sum, an average), add it to "slots" as '
                f'{{"id": "{new_id}", "formula": "...", "unit": ...}} and set "answer" to '
                f'"{new_id}". Otherwise set "answer" to the id in your list that the question '
                "asks for"
            )

    if problems:
        return None, problems
    return (
        Decomposition(
            slots=list(slots.values()), answer_slot=answer, answer_repaired=answer_repaired
        ),
        [],
    )


def decompose(
    llm: LLMClientProtocol,
    question: str,
    tickers: list[str],
    attempts: int = 2,
    record: list[dict[str, Any]] | None = None,
) -> tuple[Decomposition | None, int]:
    """Ask the model for the slots, at most `attempts` times. Returns (result, LLM calls used).

    `record` receives, for every attempt, what the model wrote and why the program rejected
    it, so that a refusal can say what went wrong.
    """
    problems: list[str] | None = None
    for call in range(1, attempts + 1):
        payload = llm.generate_json(
            user_prompt=build_decompose_prompt(question, tickers, problems),
            system_prompt=DECOMPOSE_SYSTEM,
        )
        if not isinstance(payload, dict):
            payload = {}
        decomposition, problems = parse_decomposition(payload, tickers)
        if record is not None:
            record.append({"reply": payload, "problems": list(problems)})
        if decomposition is not None:
            return decomposition, call
    return None, attempts
