"""ReAct on the proposal's action space: multi-step search with no evaluator.

One question is handled in three parts:
1. one LLM call turns the question into slots (the figures needed);
2. the agent takes up to `max_steps` steps, each ONE action chosen by one LLM call:
   SEARCH, OPEN, PROPOSE, CALC, ANSWER or REFUSE;
3. the final check: every proposed claim goes through the six rule checks, and the system
   answers only if every slot is covered by a passing claim. Otherwise it refuses and says why.

Nothing judges a step while the agent works: after PROPOSE it is only told that the claim
was recorded. The verifier runs once, at the end. That is what makes this ReAct and not VG-RAG.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from pydantic import BaseModel, Field

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.schemas import RAGResult, StepTrace
from vg_rag.verifier.claim_checks import (
    Claim,
    ClaimVerdict,
    SourcePage,
    best_verdict,
    declared_unit,
    normalize_text,
    number_readings,
    unit_scale,
    verify_claim,
)

from .environment import Environment
from .slots import Decomposition, decompose, evaluate_formula

REACT_SYSTEM = (
    "You are a careful financial analyst. You answer a question by reading company reports "
    "step by step. At every step you reply with exactly ONE action as a single JSON object "
    "and nothing else."
)

ACTIONS_HELP = """Choose ONE action and reply with its JSON object only:
{"action": "SEARCH", "query": "<search words>", "ticker": "<optional>", "period": "<optional>", "scope": "<optional>"}
  find pages. The three filters are optional.
{"action": "OPEN", "page": "<page ref such as P2>"}
  read one page in full.
{"action": "PROPOSE", "slot": "<slot id>", "value": <number>, "unit": "<unit of that number>", "quote": "<text copied from the page>", "page": "<page ref>"}
  record a figure for a lookup slot. Copy the quote word for word from that page; it must contain the number.
{"action": "CALC", "slot": "<derived slot id>"}
  let the program compute a derived figure from the figures recorded so far.
{"action": "ANSWER"}
  finish: every lookup slot has a recorded figure.
{"action": "REFUSE", "reason": "<why>"}
  finish: the available reports do not contain the figures."""

LAST_STEP_HELP = (
    'This is the last step. Reply with {"action": "ANSWER"} or '
    '{"action": "REFUSE", "reason": "<why>"}.'
)

REFUSED_TEXT = "REFUSED (the reasons are in the last step of the trace)"


class AgentConfig(BaseModel):
    """Settings of one episode."""

    max_steps: int = 18  # action steps after the slot call: 1 + max_steps LLM calls at most
    snippet_chars: int = 500  # how much of each page a SEARCH shows
    open_chars: int = 6000  # how much of a page an OPEN shows
    history_lines: int = 12  # how many past steps the prompt lists


class Decision(BaseModel):
    """Outcome of the final check."""

    answered: bool
    value: float | None = None
    unit: str | None = None
    accepted: dict[str, Claim] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


@dataclass
class Episode:
    """Everything that changes while the agent works on one question."""

    decomposition: Decomposition
    env: Environment
    claims: dict[str, list[Claim]] = field(default_factory=dict)
    pages: list[SourcePage] = field(default_factory=list)  # P1, P2, ... in order of appearance
    view: list[SourcePage] = field(default_factory=list)  # what is on screen now
    view_is_full_page: bool = False
    last_query: str = ""
    history: list[str] = field(default_factory=list)
    traces: list[StepTrace] = field(default_factory=list)
    refusal_reason: str | None = None

    def ref(self, page: SourcePage) -> str:
        """Short name of a page inside this episode: P1 stands for one (document, page) pair."""
        for index, known in enumerate(self.pages, start=1):
            if (known.doc_id, known.page) == (page.doc_id, page.page):
                return f"P{index}"
        self.pages.append(page)
        return f"P{len(self.pages)}"

    def page_of(self, ref: Any) -> SourcePage | None:
        label = str(ref or "").strip().upper()
        if label.isdigit():  # a bare "2" is read as P2
            label = f"P{label}"
        if label.startswith("P") and label[1:].isdigit() and 1 <= int(label[1:]) <= len(self.pages):
            return self.pages[int(label[1:]) - 1]
        return None


@dataclass
class Rollout:
    """One finished episode: the decision, the trace and what it cost."""

    decision: Decision
    episode: Episode
    llm_calls: int


# --- values and units ----------------------------------------------------------------------


def base_value(claim: Claim) -> float:
    """A claim's value in the base unit (đồng, USD, ...). Percentages stay as written."""
    percent, scale = unit_scale(claim.unit)
    return claim.value if percent else claim.value * scale


def in_unit(value: float, unit: str | None) -> float:
    """A base-unit value expressed in `unit`."""
    percent, scale = unit_scale(unit)
    return value if percent else value / scale


def slot_values(decomposition: Decomposition, chosen: dict[str, Claim]) -> dict[str, float]:
    """Base values of every slot that can be filled from the chosen claims.

    Lookup slots take their claim's value. Derived slots are computed by the program from
    their operands, and stay empty while an operand is missing.
    """
    values = {slot_id: base_value(claim) for slot_id, claim in chosen.items()}
    derived = [slot for slot in decomposition.slots if slot.is_derived]
    for _ in derived:  # enough passes for a derived slot that depends on another derived slot
        for slot in derived:
            if slot.slot_id not in values and all(op in values for op in slot.operands):
                result = evaluate_formula(slot.formula or "", {op: values[op] for op in slot.operands})
                if result is not None:
                    values[slot.slot_id] = result
    return values


# --- the final check -----------------------------------------------------------------------


def decide(decomposition: Decomposition, claims: dict[str, list[Claim]], env: Environment) -> Decision:
    """Answer only if every slot is covered by a claim that passes all six checks."""
    accepted: dict[str, Claim] = {}
    reasons: list[str] = []
    for slot in decomposition.slots:
        if slot.is_derived:
            continue
        verdicts: list[ClaimVerdict] = []
        for claim in claims.get(slot.slot_id, []):
            verdict = verify_claim(claim, slot, env.open(claim.doc_id, claim.page), env.tau)
            verdicts.append(verdict)
            if verdict.passed:
                accepted[slot.slot_id] = claim  # the most recent passing claim is kept
        if slot.slot_id not in accepted:
            best = best_verdict(verdicts)
            why = "no claim was proposed" if best is None else "failed " + ", ".join(best.failed)
            reasons.append(f"{slot.slot_id}: {why}")

    values = slot_values(decomposition, accepted)
    for slot in decomposition.slots:
        if slot.is_derived and slot.slot_id not in values:
            reasons.append(f"{slot.slot_id}: cannot be computed from its operands")
    if reasons:
        return Decision(answered=False, accepted=accepted, reasons=reasons)

    answer = decomposition.by_id()[decomposition.answer_slot]
    claim = accepted.get(answer.slot_id)
    if claim is not None and not answer.unit:
        return Decision(answered=True, value=claim.value, unit=claim.unit, accepted=accepted)
    return Decision(
        answered=True,
        value=in_unit(values[answer.slot_id], answer.unit),
        unit=answer.unit,
        accepted=accepted,
    )


# --- what the agent sees -------------------------------------------------------------------


def snippet(text: str, query: str, chars: int) -> str:
    """A window of the page that starts near the first query word found in it."""
    if len(text) <= chars:
        return text
    lowered = text.lower()
    hits = [lowered.find(word) for word in normalize_text(query).split() if len(word) >= 3]
    start = max(0, min((hit for hit in hits if hit >= 0), default=0) - chars // 5)
    return ("..." if start else "") + text[start : start + chars] + "..."


def page_header(episode: Episode, page: SourcePage) -> str:
    parts = [episode.ref(page), page.ticker or "?", page.period or "?", page.scope or "?"]
    unit = declared_unit(page)
    if unit:
        parts.append(f"unit: {unit}")
    return "[" + " | ".join(parts) + "]"


def render_slots(episode: Episode) -> list[str]:
    latest = {slot_id: items[-1] for slot_id, items in episode.claims.items() if items}
    values = slot_values(episode.decomposition, latest)
    lines: list[str] = []
    for slot in episode.decomposition.slots:
        if slot.is_derived:
            state = f"computed: {values[slot.slot_id]:g}" if slot.slot_id in values else "not computed yet"
            lines.append(f"- {slot.slot_id} (derived): {slot.formula} -> {state}")
            continue
        wanted = f" | wanted unit: {slot.unit}" if slot.unit else ""
        claim = latest.get(slot.slot_id)
        state = (
            f"recorded: {claim.value:g} {claim.unit or ''}".rstrip() if claim else "nothing recorded yet"
        )
        lines.append(
            f"- {slot.slot_id} (lookup): {slot.metric} | {slot.ticker} | {slot.period} | "
            f"{slot.scope}{wanted} -> {state}"
        )
    return lines


def build_step_prompt(question: str, episode: Episode, steps_left: int, config: AgentConfig) -> str:
    lines = [f"Question: {question}"]
    if episode.env.tau is not None:
        lines.append(
            f"Question date: {episode.env.tau.isoformat()}. "
            "Only reports published on or before this date exist."
        )
    lines += ["", "Slots (the figures needed):", *render_slots(episode), "", "Steps so far:"]
    lines += episode.history[-config.history_lines :] or ["(none yet)"]

    lines += ["", "On screen:"]
    if not episode.view:
        lines.append("(nothing yet: start with a SEARCH)")
    for page in episode.view:
        shown = (
            page.text[: config.open_chars]
            if episode.view_is_full_page
            else snippet(page.text, episode.last_query, config.snippet_chars)
        )
        lines += [page_header(episode, page), shown, ""]

    lines += ["", f"Steps left: {steps_left}", LAST_STEP_HELP if steps_left <= 1 else ACTIONS_HELP]
    return "\n".join(lines)


# --- one step ------------------------------------------------------------------------------


def _text(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None or str(value).strip().lower() in {"", "null", "none"}:
        return None
    return str(value).strip()


def _number(raw: Any, locale: str) -> float | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    token = str(raw or "").strip().lstrip("-").strip("()")
    readings = number_readings(token, locale)
    if not readings:
        return None
    return -readings[0] if str(raw).strip().startswith(("-", "(")) else readings[0]


def apply_action(payload: dict[str, Any], episode: Episode) -> tuple[str, bool]:
    """Carry out one action. Returns (the line added to the history, whether the episode ends)."""
    name = str(payload.get("action") or "").strip().upper()

    if name == "SEARCH":
        query = _text(payload, "query")
        if not query:
            return "SEARCH without a query: ignored", False
        pages = episode.env.search(
            query,
            ticker=_text(payload, "ticker"),
            period=_text(payload, "period"),
            scope=_text(payload, "scope"),
        )
        episode.view, episode.view_is_full_page, episode.last_query = pages, False, query
        refs = ", ".join(episode.ref(page) for page in pages) or "no pages"
        return f'SEARCH "{query}" -> {refs}', False

    if name == "OPEN":
        known = episode.page_of(payload.get("page"))
        page = episode.env.open(known.doc_id, known.page) if known else None
        if page is None:
            return f"OPEN {payload.get('page')!r}: no such page", False
        episode.view, episode.view_is_full_page = [page], True
        return f"OPEN {episode.ref(page)}", False

    if name == "PROPOSE":
        slot = episode.decomposition.by_id().get(_text(payload, "slot") or "")
        page = episode.page_of(payload.get("page"))
        if slot is None or slot.is_derived:
            return f"PROPOSE for {payload.get('slot')!r}: not a lookup slot, ignored", False
        if page is None:
            return f"PROPOSE {slot.slot_id}: unknown page ref {payload.get('page')!r}, ignored", False
        value = _number(payload.get("value"), page.number_locale)
        if value is None:
            return f"PROPOSE {slot.slot_id}: value {payload.get('value')!r} is not a number, ignored", False
        claim = Claim(
            slot_id=slot.slot_id,
            value=value,
            unit=_text(payload, "unit"),
            quote=_text(payload, "quote") or "",
            doc_id=page.doc_id,
            page=page.page,
        )
        episode.claims.setdefault(slot.slot_id, []).append(claim)
        shown = f"{value:g} {claim.unit or ''}".rstrip()
        return f"PROPOSE {slot.slot_id} = {shown} ({episode.ref(page)}) -> recorded", False

    if name == "CALC":
        slot = episode.decomposition.by_id().get(_text(payload, "slot") or "")
        if slot is None or not slot.is_derived:
            return f"CALC {payload.get('slot')!r}: not a derived slot, ignored", False
        latest = {slot_id: items[-1] for slot_id, items in episode.claims.items() if items}
        values = slot_values(episode.decomposition, latest)
        if slot.slot_id not in values:
            return f"CALC {slot.slot_id}: its operands are not all recorded yet", False
        return f"CALC {slot.slot_id} = {values[slot.slot_id]:g}", False

    if name == "ANSWER":
        return "ANSWER", True

    if name == "REFUSE":
        episode.refusal_reason = _text(payload, "reason") or "no reason given"
        return f"REFUSE: {episode.refusal_reason}", True

    return f"invalid action {name!r}: ignored", False


# --- the pipeline --------------------------------------------------------------------------


def page_id(page: SourcePage) -> str:
    return page.source_id or f"{page.doc_id}#p{page.page}"


def slots_trace(decomposition: Decomposition) -> StepTrace:
    """Step 0 of every trace: the slots the question was turned into."""
    parts = [
        f"{slot.slot_id}={slot.formula}"
        if slot.is_derived
        else f"{slot.slot_id}={slot.metric}|{slot.ticker}|{slot.period}|{slot.scope}"
        for slot in decomposition.slots
    ]
    summary = "SLOTS " + "; ".join(parts) + f"; answer={decomposition.answer_slot}"
    return StepTrace(step=0, query="slots", action_taken=summary)


def build_result(
    mode: str,
    question: str,
    sample_id: str,
    decision: Decision,
    episode: Episode | None,
    traces: list[StepTrace],
    llm_calls: int,
    started: float,
) -> RAGResult:
    """Pack a decision into the repo's result record. `verified` means "the system answered"."""
    cited: list[str] = []
    if episode is not None:
        for claim in decision.accepted.values():
            page = episode.env.open(claim.doc_id, claim.page)
            if page is not None and page_id(page) not in cited:
                cited.append(page_id(page))
    answer_text = REFUSED_TEXT
    if decision.answered and decision.value is not None:
        answer_text = f"{decision.value:g} {decision.unit or ''}".rstrip()
    return RAGResult(
        sample_id=sample_id,
        mode=mode,
        question=question,
        final_answer=answer_text,
        final_numeric=decision.value if decision.answered else None,
        final_unit=decision.unit if decision.answered else None,
        cited_chunk_ids=cited,
        retrieved_chunk_ids=[page_id(page) for page in episode.pages] if episode else [],
        verified=decision.answered,
        num_steps=llm_calls,
        latency_seconds=time.perf_counter() - started,
        steps=traces,
    )


class ReActPipeline:
    """Multi-step search with the six actions and no evaluator; the six checks run at the end."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: AgentConfig | None = None,
    ) -> None:
        self.llm = llm
        self.environment_factory = environment_factory
        self.config = config or AgentConfig()

    def rollout(
        self,
        question: str,
        decomposition: Decomposition,
        env: Environment,
        temperature: float | None = None,
    ) -> Rollout:
        """Run the action steps for one question whose slots are already known."""
        episode = Episode(decomposition=decomposition, env=env)
        calls = 0
        for step in range(1, self.config.max_steps + 1):
            steps_left = self.config.max_steps - step + 1
            payload = self.llm.generate_json(
                user_prompt=build_step_prompt(question, episode, steps_left, self.config),
                system_prompt=REACT_SYSTEM,
                temperature=temperature,
            )
            calls += 1
            before = len(episode.pages)
            line, done = apply_action(payload if isinstance(payload, dict) else {}, episode)
            episode.history.append(f"{step}. {line}")
            episode.traces.append(
                StepTrace(
                    step=step,
                    query=json.dumps(payload, ensure_ascii=False, default=str)[:600],
                    retrieved_chunk_ids=[page_id(page) for page in episode.pages[before:]],
                    action_taken=line,
                )
            )
            if done:
                break

        decision = decide(decomposition, episode.claims, env)
        if episode.refusal_reason is not None:
            # The agent chose to refuse: respect it even if some claims would have passed.
            decision = Decision(
                answered=False,
                accepted=decision.accepted,
                reasons=[f"the agent refused: {episode.refusal_reason}", *decision.reasons],
            )
        outcome = "answered" if decision.answered else "refused: " + "; ".join(decision.reasons)
        episode.traces.append(
            StepTrace(step=len(episode.traces) + 1, query="final check", action_taken=outcome)
        )
        return Rollout(decision=decision, episode=episode, llm_calls=calls)

    def run(
        self,
        question: str,
        sample_id: str = "",
        tau: date | None = None,
        **_: Any,
    ) -> RAGResult:
        started = time.perf_counter()
        env = self.environment_factory(tau)
        decomposition, calls = decompose(self.llm, question, env.tickers())
        if decomposition is None:
            trace = StepTrace(step=1, query="slots", action_taken="refused: question not understood")
            refusal = Decision(answered=False, reasons=["question not understood"])
            return build_result("react", question, sample_id, refusal, None, [trace], calls, started)

        rollout = self.rollout(question, decomposition, env)
        return build_result(
            "react",
            question,
            sample_id,
            rollout.decision,
            rollout.episode,
            [slots_trace(decomposition), *rollout.episode.traces],
            calls + rollout.llm_calls,
            started,
        )
