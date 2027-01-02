"""The agent loop shared by ReAct, Multi-rollout Voting and VG-RAG.

One question is handled in three parts:
1. one LLM call turns the question into slots (the figures needed);
2. the agent takes up to `max_steps` steps. At each step the LLM writes `candidates`
   candidate actions (SEARCH, OPEN, PROPOSE, CALC, ANSWER or REFUSE) and one is carried out;
3. the final check: every proposed claim goes through the six rule checks, and the system
   answers only if every slot is covered by a passing claim. Otherwise it refuses and says why.

The methods differ only in what the verifier is used for while the agent works (`AgentConfig`):
- ReAct: nothing. One candidate per step and no feedback; the checks run once, at the end.
- VG-RAG: the checks run after every PROPOSE, and their result is used in three ways:
  (1) the failed checks come back to the agent as fixed sentences,
  (2) among the candidates of a step, the one with the highest Phi is carried out,
  (3) the system answers as soon as Phi = 1, and refuses at once when no document
      available at the question date can hold a slot.
- Self-Eval Search: VG-RAG with the LLM as the judge of each claim instead of the rule checks.
  Its judging calls are paid from the same budget, and the final check still uses the rules.
In VG-RAG the checks used at each step and at the end are the same function.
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
    Slot,
    SourcePage,
    best_verdict,
    declared_unit,
    feedback_lines,
    normalize_text,
    number_readings,
    open_failures,
    parse_period,
    phi,
    quote_on_page,
    scope_key,
    unit_scale,
    verify_claim,
)

from .environment import Environment, fits_slot
from .slots import Decomposition, decompose, evaluate_formula, label_key

# What judges one claim. VG-RAG uses the six rule checks; a baseline can pass another judge.
Judge = Callable[[Claim, Slot, SourcePage | None, date | None], ClaimVerdict]

AGENT_SYSTEM = (
    "You are a careful financial analyst. You answer a question by reading company reports "
    "step by step. At every step you reply with exactly ONE action as a single JSON object "
    "and nothing else."
)

# How a claim must be written. The same text goes to every method that writes claims, so
# that no method is told more than another about what the checks expect.
CLAIM_RULES = (
    "How to write a claim:\n"
    '- "quote": copy it from the page character for character: a row label followed by the '
    "number. Keep brackets, dashes and commas as printed and add nothing of your own, no $ "
    "sign and no extra words.\n"
    '- "value": the number in the quote, written as a plain number. For a number printed in '
    "brackets, leave the brackets out.\n"
    '- "unit": the unit of that number as the page states it, for example "USD millions" '
    "under a table headed (Millions).\n"
    '- "page": the ref of the page the quote was copied from, for example "P2".\n'
    "- When the pages do not show a figure, write no claim for it. Never write a placeholder "
    "such as 0.\n"
    'Example: a page prints the lines "Purchases of equipment", "(1,234)", "(1,100)" in a '
    'table headed (Millions). A correct claim has "value": 1234, "unit": "USD millions", '
    '"quote": "Purchases of equipment (1,234)" and the ref of that page as "page".'
)

_HELP_HEAD = "Choose ONE action and reply with its JSON object only:"
_HELP = {
    "SEARCH": (
        '{"action": "SEARCH", "query": "<search words>", "ticker": "<optional>", '
        '"period": "<optional>", "scope": "<optional>"}\n'
        "  find pages. The three filters are optional; write them as the slot writes them. "
        "A search shows the part of each page nearest to the search words: OPEN a page to "
        "read all of it. "
        "The same search is not carried out twice: after a search, OPEN one of its pages "
        "or PROPOSE from them."
    ),
    "OPEN": '{"action": "OPEN", "page": "<page ref such as P2>"}\n  read one page in full.',
    "PROPOSE": (
        '{"action": "PROPOSE", "slot": "<slot id>", "value": <number>, '
        '"unit": "<unit of that number>", "quote": "<text copied from the page>", '
        '"page": "<page ref>"}\n'
        "  record a figure for a lookup slot, written by the rules below."
    ),
    "CALC": (
        '{"action": "CALC", "slot": "<derived slot id>"}\n'
        "  let the program compute a derived figure from the figures recorded so far."
    ),
    "ANSWER": '{"action": "ANSWER"}\n  finish: every lookup slot has a recorded figure.',
    "REFUSE": (
        '{"action": "REFUSE", "reason": "<why>"}\n'
        "  finish: the available reports do not contain the figures."
    ),
}
ACTIONS_HELP = "\n".join([_HELP_HEAD, *_HELP.values(), CLAIM_RULES])
GUIDED_HELP = "\n".join(
    [
        _HELP_HEAD,
        *(text for name, text in _HELP.items() if name != "ANSWER"),
        "Every PROPOSE is checked by fixed rules as soon as it is made. When every slot is "
        "verified the system answers by itself, so there is no ANSWER action here.",
        CLAIM_RULES,
    ]
)
LAST_STEP_HELP = (
    'This is the last step. Reply with {"action": "ANSWER"} or '
    '{"action": "REFUSE", "reason": "<why>"}.'
)

REFUSED_TEXT = "REFUSED (the reasons are in the last step of the trace)"


class AgentConfig(BaseModel):
    """Settings of one episode. The defaults are ReAct; `vg_rag_config` switches the rest on."""

    max_steps: int = 18  # T: steps after the slot call
    candidates: int = 1  # N: candidate actions the LLM writes per step (N LLM calls a step)
    candidate_temperature: float = 0.7  # sampling temperature when candidates > 1
    feedback: bool = False  # tell the agent which checks each claim failed
    tag_pages: bool = False  # label each page on screen with the open slots it can serve
    stop_at_phi: bool = False  # answer as soon as Phi = 1, and accept ANSWER only then
    strong_refusal: bool = False  # refuse at once when no document can hold a lookup slot
    call_budget: int | None = None  # cap on LLM calls after the slot call, judging included
    adaptive_candidates: bool = False  # allocate N in [1, k] per step from remaining budget & progress
    adaptive_base_candidates: int = 2  # desired k on step 1 or after progress (new page or Phi gain)
    adaptive_stall_candidates: int = 3  # desired k after a step without progress
    # Page text one prompt may show. A SEARCH shares it equally among the pages it found,
    # an OPEN gives it all to one page. The single pass shows 9000 characters in its one
    # prompt; here 6000, because this prompt also carries the history and the action list
    # and must fit the model's context window.
    search_chars: int = 6000
    open_chars: int = 6000
    history_lines: int = 12  # how many past steps the prompt lists

    @property
    def guided(self) -> bool:
        """True when claims are checked while the agent works, not only at the end."""
        return (
            self.feedback
            or self.stop_at_phi
            or self.candidates > 1
            or self.adaptive_candidates
        )


class Decision(BaseModel):
    """Outcome of one question.

    `kind` says how it ended: "answered"; "weak" (the steps ran out or the final check failed:
    the figure may exist but was not found); "strong" (no document available at the question
    date can hold a slot); "agent" (the agent chose REFUSE); "not_understood".
    """

    answered: bool
    kind: str = "answered"
    value: float | None = None
    unit: str | None = None
    accepted: dict[str, Claim] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


def outcome_text(decision: Decision) -> str:
    if decision.answered:
        return "answered"
    return f"refused ({decision.kind}): " + "; ".join(decision.reasons)


@dataclass
class Episode:
    """Everything that changes while the agent works on one question (the state s_t)."""

    decomposition: Decomposition
    env: Environment
    claims: dict[str, list[Claim]] = field(default_factory=dict)
    # One verdict per claim, in the same order. Filled only when the loop is guided.
    verdicts: dict[str, list[ClaimVerdict]] = field(default_factory=dict)
    judgments: dict[tuple, ClaimVerdict] = field(default_factory=dict)  # one per distinct claim
    pages: list[SourcePage] = field(default_factory=list)  # P1, P2, ... in order of appearance
    view: list[SourcePage] = field(default_factory=list)  # what is on screen now
    view_is_full_page: bool = False
    last_query: str = ""
    searches: set[tuple] = field(default_factory=set)  # the searches carried out so far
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

    def phi(self) -> float:
        """Phi of the current state: mean progress over all slots."""
        return phi(self.decomposition.slots, self.verdicts)

    def phi_with(self, slot_id: str, verdict: ClaimVerdict) -> float:
        """Phi of the state that would follow if one more claim with this verdict were recorded."""
        trial = {**self.verdicts, slot_id: [*self.verdicts.get(slot_id, []), verdict]}
        return phi(self.decomposition.slots, trial)

    def latest(self) -> dict[str, Claim]:
        """Per slot, the claim proposed last."""
        return {slot_id: items[-1] for slot_id, items in self.claims.items() if items}

    def verified(self) -> dict[str, Claim]:
        """Per slot, the first claim that passed every check. Once there, it stays."""
        chosen: dict[str, Claim] = {}
        for slot_id, verdicts in self.verdicts.items():
            for claim, verdict in zip(self.claims.get(slot_id, []), verdicts, strict=False):
                if verdict.passed:
                    chosen[slot_id] = claim
                    break
        return chosen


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
    their operands, and stay empty while an operand is missing. The LLM never computes.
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


def answer_decision(
    decomposition: Decomposition, accepted: dict[str, Claim], values: dict[str, float]
) -> Decision:
    """The answer, once the answer slot has a value: in the unit the question asks for."""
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


def decide(decomposition: Decomposition, claims: dict[str, list[Claim]], env: Environment) -> Decision:
    """Answer only if every slot is covered by a claim that passes all six checks.

    Per lookup slot the first passing claim is kept. This is the acceptance rule of every
    multi-step method, whatever guided the agent on the way.
    """
    accepted: dict[str, Claim] = {}
    reasons: list[str] = []
    for slot in decomposition.slots:
        if slot.is_derived:
            continue
        verdicts: list[ClaimVerdict] = []
        for claim in claims.get(slot.slot_id, []):
            verdict = verify_claim(claim, slot, env.open(claim.doc_id, claim.page), env.tau)
            verdicts.append(verdict)
            if verdict.passed and slot.slot_id not in accepted:
                accepted[slot.slot_id] = claim
        if slot.slot_id not in accepted:
            best = best_verdict(verdicts)
            why = "no claim was proposed" if best is None else "failed " + ", ".join(best.failed)
            reasons.append(f"{slot.slot_id}: {why}")

    values = slot_values(decomposition, accepted)
    for slot in decomposition.slots:
        if slot.is_derived and slot.slot_id not in values:
            reasons.append(f"{slot.slot_id}: cannot be computed from its operands")
    if reasons:
        return Decision(answered=False, kind="weak", accepted=accepted, reasons=reasons)
    return answer_decision(decomposition, accepted, values)


def unavailable_slots(decomposition: Decomposition, env: Environment) -> list[str]:
    """Strong refusal: lookup slots for which the index has no document at all.

    The index lists the visible documents with the slot's ticker, period and scope. When it
    is empty no claim for the slot can ever pass, so searching would only spend the budget.
    """
    where = "is available at the question date" if env.tau is not None else "is in the corpus"
    reasons: list[str] = []
    for slot in decomposition.slots:
        if slot.is_derived:
            continue
        documents = env.index(slot)
        if documents is not None and not documents:
            reasons.append(f"{slot.slot_id}: no document for this slot {where}")
    return reasons


# --- what the agent sees -------------------------------------------------------------------


def shown_claims(episode: Episode, config: AgentConfig) -> dict[str, Claim]:
    """The claims the agent is shown as its figures: verified ones when it gets feedback."""
    return episode.verified() if config.feedback else episode.latest()


def snippet(text: str, query: str, chars: int) -> str:
    """A window of the page that starts near the first query word found in it."""
    if len(text) <= chars:
        return text
    lowered = text.lower()
    hits = [lowered.find(word) for word in normalize_text(query).split() if len(word) >= 3]
    start = max(0, min((hit for hit in hits if hit >= 0), default=0) - chars // 5)
    return ("..." if start else "") + text[start : start + chars] + "..."


def fitting_slots(page: SourcePage, episode: Episode) -> list[str]:
    """Open lookup slots this page can serve: its ticker, period and scope all fit."""
    slots = episode.decomposition.slots
    open_ids = {slot_id for slot_id, _ in open_failures(slots, episode.verdicts)}
    return [slot.slot_id for slot in slots if slot.slot_id in open_ids and fits_slot(slot, page)]


def page_header(episode: Episode, page: SourcePage, config: AgentConfig) -> str:
    parts = [episode.ref(page), page.ticker or "?", page.period or "?", page.scope or "?"]
    unit = declared_unit(page)
    if unit:
        parts.append(f"unit: {unit}")
    if config.tag_pages:
        fits = fitting_slots(page, episode)
        parts.append("fits: " + ", ".join(fits) if fits else "fits no open slot")
    return "[" + " | ".join(parts) + "]"


def render_slots(episode: Episode, config: AgentConfig) -> list[str]:
    chosen = shown_claims(episode, config)
    values = slot_values(episode.decomposition, chosen)
    lines: list[str] = []
    for slot in episode.decomposition.slots:
        if slot.is_derived:
            state = f"computed: {values[slot.slot_id]:g}" if slot.slot_id in values else "not computed yet"
            lines.append(f"- {slot.slot_id} (derived): {slot.formula} -> {state}")
            continue
        wanted = f" | wanted unit: {slot.unit}" if slot.unit else ""
        claim = chosen.get(slot.slot_id)
        figure = f"{claim.value:g} {claim.unit or ''}".rstrip() if claim else ""
        best = best_verdict(episode.verdicts.get(slot.slot_id, [])) if config.feedback else None
        if claim and config.feedback:
            state = f"verified: {figure}"
        elif claim:
            state = f"recorded: {figure}"
        elif best is not None:
            state = "not verified yet: the best claim failed " + ", ".join(best.failed)
        else:
            state = "nothing recorded yet"
        lines.append(
            f"- {slot.slot_id} (lookup): {slot.metric} | {slot.ticker} | {slot.period} | "
            f"{slot.scope}{wanted} -> {state}"
        )
    return lines


def feedback_block(episode: Episode) -> list[str]:
    """F_t as fixed sentences: for each unfinished slot, what its best claim failed."""
    by_id = episode.decomposition.by_id()
    lines: list[str] = []
    for slot_id, failed in open_failures(episode.decomposition.slots, episode.verdicts):
        if failed != ["missing"]:
            lines += feedback_lines(by_id[slot_id], failed)
    return lines


def build_step_prompt(
    question: str,
    episode: Episode,
    steps_left: int,
    config: AgentConfig,
    *,
    calls_left: int | None = None,
    step_calls: int | None = None,
) -> str:
    lines = [f"Question: {question}"]
    if episode.env.tau is not None:
        lines.append(
            f"Question date: {episode.env.tau.isoformat()}. "
            "Only reports published on or before this date exist."
        )
    lines += ["", "Slots (the figures needed):", *render_slots(episode, config), "", "Steps so far:"]
    lines += episode.history[-config.history_lines :] or ["(none yet)"]

    notes = feedback_block(episode) if config.feedback else []
    if notes:
        lines += ["", "Verifier feedback (fixed rules, no model wrote this):", *notes]

    lines += ["", "On screen:"]
    if not episode.view:
        lines.append("(nothing yet: start with a SEARCH)")
    share = config.search_chars // max(1, len(episode.view))
    for page in episode.view:
        shown = (
            page.text[: config.open_chars]
            if episode.view_is_full_page
            else snippet(page.text, episode.last_query, share)
        )
        lines += [page_header(episode, page, config), shown, ""]

    if config.stop_at_phi:
        actions = GUIDED_HELP
    else:
        actions = LAST_STEP_HELP if steps_left <= 1 else ACTIONS_HELP
    if config.adaptive_candidates and calls_left is not None and step_calls is not None:
        lines += [
            "",
            f"Call budget left: {calls_left} (this step uses {step_calls})",
            f"Steps left (at most): {steps_left}",
            actions,
        ]
    else:
        lines += ["", f"Steps left: {steps_left}", actions]
    return "\n".join(lines)


# --- one step ------------------------------------------------------------------------------


@dataclass
class Candidate:
    """One action the LLM wrote, after parsing: what to do, or why it cannot be done."""

    kind: str
    problem: str | None = None  # set when the action cannot be carried out
    query: str = ""
    filters: dict[str, str | None] = field(default_factory=dict)
    page: SourcePage | None = None
    slot: Slot | None = None
    claim: Claim | None = None
    verdict: ClaimVerdict | None = None  # filled when the candidate is scored
    reason: str = ""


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


def search_filters(payload: dict[str, Any], episode: Episode) -> dict[str, str | None]:
    """The filters a SEARCH is carried out with.

    The LLM writes the filters freely, and a filter the index cannot match is worse than
    none: "ATVI" is not how the index spells Activision Blizzard. So each filter is kept
    only in a form the index knows, and dropped otherwise:
    - ticker: the index's own spelling of a company it holds.
    - period: kept when a year can be read from it.
    - scope: kept when it says consolidated or separate.
    Nothing is added that the LLM did not write.
    """
    known = {label_key(ticker): ticker for ticker in episode.env.tickers()}
    ticker = known.get(label_key(_text(payload, "ticker") or ""))
    period = _text(payload, "period")
    if parse_period(period)[0] is None:
        period = None
    scope = scope_key(_text(payload, "scope"))
    if scope not in {"consolidated", "separate"}:
        scope = None
    return {"ticker": ticker, "period": period, "scope": scope}


def search_key(query: str, filters: dict[str, str | None]) -> tuple:
    """What makes two searches the same search: the same words and the same filters.

    The order of the words and the way the period is written ("2018", "FY2018") do not count.
    """
    words = frozenset(normalize_text(query).split())
    return (words, filters.get("ticker"), parse_period(filters.get("period")), filters.get("scope"))


def page_for_claim(payload: dict[str, Any], episode: Episode) -> SourcePage | None:
    """The page a PROPOSE is about.

    Normally the LLM names it. When it writes no page at all, the page is taken from the
    screen only if there is no doubt which one is meant: the one page open in full, or the
    only page on screen that contains the quote word for word. The claim then goes through
    all six checks on that page, as any other claim does.
    """
    if _text(payload, "page") is not None:
        return episode.page_of(payload.get("page"))
    if episode.view_is_full_page and len(episode.view) == 1:
        return episode.view[0]
    quote = _text(payload, "quote") or ""
    holding = [page for page in episode.view if quote_on_page(quote, page.text)]  # as the quote check
    return holding[0] if len(holding) == 1 else None


def action_name(payload: dict[str, Any]) -> str:
    """Which action a reply asks for.

    The LLM sometimes writes a claim alone, {"slot": ..., "value": ..., "quote": ..., "page": ...},
    and leaves out "action": "PROPOSE". A reply that names no action but gives a slot and a
    value is read as that PROPOSE: no other action carries a value, so there is no doubt what
    was meant. The claim is then checked like any other. A reply that names an action keeps it.
    """
    name = str(payload.get("action") or "").strip().upper()
    if not name and _text(payload, "slot") is not None and payload.get("value") is not None:
        return "PROPOSE"
    return name


def prepare(payload: dict[str, Any], episode: Episode, config: AgentConfig) -> Candidate:
    """Read one LLM reply as an action. Nothing in the episode changes here."""
    name = action_name(payload)
    by_id = episode.decomposition.by_id()

    if name == "SEARCH":
        query = _text(payload, "query")
        if not query:
            return Candidate(name, problem="SEARCH without a query: ignored")
        filters = search_filters(payload, episode)
        if search_key(query, filters) in episode.searches:
            # The index does not change within a question, so the same search returns the
            # same pages. It is not carried out again, and so it is not a candidate either.
            problem = (
                f'SEARCH "{query}": already made, it returns the same pages. Not carried out: '
                "OPEN a page or PROPOSE instead"
            )
            return Candidate(name, problem=problem)
        return Candidate(name, query=query, filters=filters)

    if name == "OPEN":
        known = episode.page_of(payload.get("page"))
        page = episode.env.open(known.doc_id, known.page) if known else None
        if page is None:
            return Candidate(name, problem=f"OPEN {payload.get('page')!r}: no such page")
        on_screen = [(shown.doc_id, shown.page) for shown in episode.view]
        if episode.view_is_full_page and on_screen == [(page.doc_id, page.page)]:
            # Opening the page that is already open changes nothing, like a repeated search.
            problem = (
                f"OPEN {episode.ref(page)}: this page is already open in full. Not carried out: "
                "PROPOSE from it or OPEN another page"
            )
            return Candidate(name, problem=problem)
        return Candidate(name, page=page)

    if name == "PROPOSE":
        slot = by_id.get(_text(payload, "slot") or "")
        page = page_for_claim(payload, episode)
        if slot is None or slot.is_derived:
            problem = f"PROPOSE for {payload.get('slot')!r}: not a lookup slot, ignored"
            return Candidate(name, problem=problem)
        if page is None and _text(payload, "page") is None:
            problem = (
                f'PROPOSE {slot.slot_id}: no page given, ignored. Add "page" with the ref of '
                "the page the quote is on"
            )
            return Candidate(name, problem=problem)
        if page is None:
            problem = f"PROPOSE {slot.slot_id}: unknown page ref {payload.get('page')!r}, ignored"
            return Candidate(name, problem=problem)
        value = _number(payload.get("value"), page.number_locale)
        if value is None:
            problem = f"PROPOSE {slot.slot_id}: value {payload.get('value')!r} is not a number, ignored"
            return Candidate(name, problem=problem)
        claim = Claim(
            slot_id=slot.slot_id,
            value=value,
            unit=_text(payload, "unit"),
            quote=_text(payload, "quote") or "",
            doc_id=page.doc_id,
            page=page.page,
        )
        if config.guided and claim in episode.claims.get(slot.slot_id, []):
            return Candidate(name, problem=(
                f"PROPOSE {slot.slot_id}: identical claim already recorded. "
                "Correct the evidence, OPEN a page, or work on another slot."
            ))
        return Candidate(name, slot=slot, page=page, claim=claim)

    if name == "CALC":
        slot = by_id.get(_text(payload, "slot") or "")
        if slot is None or not slot.is_derived:
            problem = f"CALC {payload.get('slot')!r}: not a derived slot, ignored"
            return Candidate(name, problem=problem)
        return Candidate(name, slot=slot)

    if name == "ANSWER":
        if config.stop_at_phi and episode.phi() < 1.0:
            return Candidate(name, problem="ANSWER not accepted: not every slot is verified yet")
        return Candidate(name)

    if name == "REFUSE":
        return Candidate(name, reason=_text(payload, "reason") or "no reason given")

    return Candidate(name, problem=f"invalid action {name!r}: ignored")


def judge_claim(candidate: Candidate, episode: Episode, judge: Judge) -> bool:
    """Fill in the candidate's verdict. Returns True when the judge was really asked.

    The same claim is judged once per question: a repeat reuses the earlier verdict. For the
    rule checks this changes nothing; for an LLM judge it saves a call.
    """
    claim, slot = candidate.claim, candidate.slot
    if claim is None or slot is None:
        return False
    key = (claim.slot_id, claim.value, claim.unit, claim.quote, claim.doc_id, claim.page)
    if key in episode.judgments:
        candidate.verdict = episode.judgments[key]
        return False
    page = episode.env.open(claim.doc_id, claim.page)
    candidate.verdict = episode.judgments[key] = judge(claim, slot, page, episode.env.tau)
    return True


def adaptive_step_width(
    budget_left: int,
    open_slots: int,
    prev_progress: bool,
    base_candidates: int = 2,
    stall_candidates: int = 3,
) -> tuple[int, int]:
    """Choose (desired_k, actual_N) from observable agent state only.

    Returns (desired_k, 0) when budget_left <= 0 so the loop stops before requesting a
    generation. Otherwise desired_k is `base_candidates` on the first step or after a step
    that discovered a new page or increased Phi, and `stall_candidates` otherwise;
    actual_N = min(k, max(1, b - u)), clamped by budget_left so remaining calls are never exceeded.
    """
    desired_k = base_candidates if prev_progress else stall_candidates
    if budget_left <= 0:
        return desired_k, 0
    width = min(budget_left, desired_k, max(1, budget_left - open_slots))
    return desired_k, width


def choose(candidates: list[Candidate], episode: Episode, judge: Judge) -> tuple[int, int]:
    """Which candidate to carry out: the highest Phi of the next state, the first on a tie.

    Only a PROPOSE can change Phi, so only PROPOSE candidates are judged; every other action
    leaves Phi where it is. A reply that cannot be carried out is not a candidate. If none
    can be carried out, the first one is returned and the step is spent on its error message.
    Returns (index of the chosen candidate, how many times the judge was asked).
    """
    current = episode.phi()
    best_index, best_score, asked = 0, -1.0, 0
    for index, candidate in enumerate(candidates):
        if candidate.problem is not None:
            continue
        score = current
        if candidate.claim is not None and candidate.slot is not None:
            asked += judge_claim(candidate, episode, judge)
            if candidate.verdict is not None:
                score = episode.phi_with(candidate.slot.slot_id, candidate.verdict)
        if score > best_score:  # strictly greater: an earlier candidate keeps a tie
            best_index, best_score = index, score
    return best_index, asked


def execute(
    candidate: Candidate, episode: Episode, config: AgentConfig, judge: Judge
) -> tuple[str, bool]:
    """Carry out one action. Returns (the line added to the history, whether the episode ends)."""
    if candidate.problem is not None:
        return candidate.problem, False

    if candidate.kind == "SEARCH":
        known_before = len(episode.pages)
        episode.searches.add(search_key(candidate.query, candidate.filters))
        pages = episode.env.search(candidate.query, **candidate.filters)
        episode.view, episode.view_is_full_page = pages, False
        episode.last_query = candidate.query
        refs = ", ".join(episode.ref(page) for page in pages) or "no pages"
        used = " | ".join(value for value in candidate.filters.values() if value)
        line = f'SEARCH "{candidate.query}"' + (f" [{used}]" if used else "") + f" -> {refs}"
        if pages and len(episode.pages) == known_before:
            # Said in the history, so that the next step does not search for the same pages again.
            line += " (no new page)"
        return line, False

    if candidate.kind == "OPEN" and candidate.page is not None:
        episode.view, episode.view_is_full_page = [candidate.page], True
        return f"OPEN {episode.ref(candidate.page)}", False

    if candidate.kind == "PROPOSE" and candidate.claim is not None and candidate.slot is not None:
        claim, slot = candidate.claim, candidate.slot
        episode.claims.setdefault(slot.slot_id, []).append(claim)
        shown = f"{claim.value:g} {claim.unit or ''}".rstrip()
        ref = episode.ref(candidate.page) if candidate.page else "?"
        line = f"PROPOSE {slot.slot_id} = {shown} ({ref})"
        if not config.guided:
            return f"{line} -> recorded", False
        if candidate.verdict is None:
            judge_claim(candidate, episode, judge)
        verdict = candidate.verdict
        episode.verdicts.setdefault(slot.slot_id, []).append(verdict)
        if not config.feedback:
            return f"{line} -> recorded", False
        result = "passed all checks" if verdict.passed else "failed " + ", ".join(verdict.failed)
        return f"{line} -> {result}", False

    if candidate.kind == "CALC" and candidate.slot is not None:
        slot = candidate.slot
        values = slot_values(episode.decomposition, shown_claims(episode, config))
        if slot.slot_id not in values:
            return f"CALC {slot.slot_id}: its operands are not all recorded yet", False
        return f"CALC {slot.slot_id} = {values[slot.slot_id]:g}", False

    if candidate.kind == "ANSWER":
        return "ANSWER", True

    episode.refusal_reason = candidate.reason or "no reason given"
    return f"REFUSE: {episode.refusal_reason}", True


# --- results -------------------------------------------------------------------------------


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


def refusal_result(
    mode: str,
    question: str,
    sample_id: str,
    decision: Decision,
    traces: list[StepTrace],
    llm_calls: int,
    started: float,
) -> RAGResult:
    """The record of a question refused before any step was taken."""
    step = traces[-1].step + 1 if traces else 1
    final = StepTrace(step=step, query="refusal", action_taken=outcome_text(decision))
    return build_result(mode, question, sample_id, decision, None, [*traces, final], llm_calls, started)


def not_understood_result(
    mode: str,
    question: str,
    sample_id: str,
    attempts: list[dict[str, Any]],
    calls: int,
    started: float,
) -> RAGResult:
    """The record of a question whose slots could not be read.

    It keeps what the model wrote at each attempt and the problems the program found in the
    last one, so that the refusal can be traced to its cause.
    """
    problems = attempts[-1]["problems"] if attempts else []
    decision = Decision(
        answered=False, kind="not_understood", reasons=["question not understood", *problems]
    )
    replies = json.dumps([item["reply"] for item in attempts], ensure_ascii=False, default=str)
    trace = StepTrace(
        step=0, query=replies[:2000], action_taken=f"SLOTS rejected after {calls} attempt(s)"
    )
    return refusal_result(mode, question, sample_id, decision, [trace], calls, started)


# --- the pipeline --------------------------------------------------------------------------


class AgentPipeline:
    """The loop itself. A method is this class plus a name and a set of settings."""

    mode = "agent"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: AgentConfig | None = None,
        judge: Judge = verify_claim,
    ) -> None:
        self.llm = llm
        self.environment_factory = environment_factory
        self.config = config or AgentConfig()
        self.judge = judge
        # LLM calls one judgment costs: 0 for the rule checks, 1 for an LLM judge.
        self.judge_cost = int(getattr(judge, "cost", 0))
        if self.config.adaptive_candidates:
            if not self.config.stop_at_phi:
                raise ValueError("adaptive_candidates requires VG-RAG (stop_at_phi=True)")
            if self.judge is not verify_claim or self.judge_cost != 0:
                raise ValueError(
                    "adaptive_candidates is only supported with the deterministic rule verifier"
                )
            if self.config.call_budget is None or self.config.call_budget < 0:
                raise ValueError("adaptive_candidates requires a non-negative call_budget")
            if self.config.adaptive_base_candidates < 1 or self.config.adaptive_stall_candidates < 1:
                raise ValueError("adaptive candidate counts must be >= 1")

    def rollout(
        self,
        question: str,
        decomposition: Decomposition,
        env: Environment,
        temperature: float | None = None,
    ) -> Rollout:
        """Run the action steps for one question whose slots are already known."""
        config = self.config
        episode = Episode(decomposition=decomposition, env=env)
        if not config.adaptive_candidates and temperature is None and config.candidates > 1:
            temperature = config.candidate_temperature  # identical candidates would be useless
        cost = self.judge_cost if config.guided else 0
        calls = 0
        prev_progress = True

        for step in range(1, config.max_steps + 1):
            remaining_step_cap = config.max_steps - step + 1
            budget_before: int | None = None
            open_slots = 0
            desired_k = 0
            policy_reason = "init"

            if config.adaptive_candidates:
                assert config.call_budget is not None
                budget_before = config.call_budget - calls
                if budget_before <= 0:
                    break
                open_slots = len(open_failures(episode.decomposition.slots, episode.verdicts))
                policy_reason = "init" if step == 1 else ("progress" if prev_progress else "stall")
                desired_k, width = adaptive_step_width(
                    budget_left=budget_before,
                    open_slots=open_slots,
                    prev_progress=prev_progress,
                    base_candidates=config.adaptive_base_candidates,
                    stall_candidates=config.adaptive_stall_candidates,
                )
                if width < 1:
                    break
                steps_left = 1 + min(remaining_step_cap - 1, budget_before - width)
                step_temperature = (
                    temperature
                    if temperature is not None
                    else (config.candidate_temperature if width > 1 else None)
                )
                prompt = build_step_prompt(
                    question,
                    episode,
                    steps_left,
                    config,
                    calls_left=budget_before,
                    step_calls=width,
                )
            else:
                width = max(1, config.candidates)
                steps_left = remaining_step_cap
                if config.call_budget is not None:
                    # Start a step only if every candidate of it can be both written and judged.
                    left = config.call_budget - calls
                    width = min(width, left // (1 + cost))
                    if width < 1:
                        break
                    steps_left = min(steps_left, left // width)
                step_temperature = temperature
                prompt = build_step_prompt(question, episode, steps_left, config)

            calls_before = calls
            payloads: list[dict[str, Any]] = []
            for _ in range(width):
                reply = self.llm.generate_json(
                    user_prompt=prompt, system_prompt=AGENT_SYSTEM, temperature=step_temperature
                )
                calls += 1
                payloads.append(reply if isinstance(reply, dict) else {})

            candidates = [prepare(payload, episode, config) for payload in payloads]
            chosen, asked = choose(candidates, episode, self.judge) if config.guided else (0, 0)
            calls += asked * cost
            step_cost = calls - calls_before
            phi_before = episode.phi()
            pages_before = len(episode.pages)
            line, done = execute(candidates[chosen], episode, config, self.judge)
            phi_after = episode.phi()
            new_pages = len(episode.pages) - pages_before
            prev_progress = new_pages > 0 or (phi_after > phi_before + 1e-12)

            episode.history.append(f"{step}. {line}")
            logged = line
            if config.guided:
                logged += f" | phi {phi_before:.2f} -> {phi_after:.2f}"
            if width > 1:
                logged += f" | candidate {chosen + 1} of {width}"
            if config.adaptive_candidates and budget_before is not None:
                budget_after = budget_before - step_cost
                logged += (
                    f" | policy adaptive({policy_reason}) "
                    f"b={budget_before}->{budget_after} u={open_slots} k={desired_k} N={width} "
                    f"cost={step_cost} new_pages={new_pages}"
                )
            raw = payloads[0] if width == 1 else {"chosen": chosen + 1, "candidates": payloads}
            episode.traces.append(
                StepTrace(
                    step=step,
                    query=json.dumps(raw, ensure_ascii=False, default=str)[: 600 * width],
                    retrieved_chunk_ids=[page_id(page) for page in episode.pages[pages_before:]],
                    action_taken=logged,
                )
            )
            if done or (config.stop_at_phi and phi_after >= 1.0):
                break

        decision = decide(decomposition, episode.claims, env)
        if episode.refusal_reason is not None:
            # The agent chose to refuse: respect it even if some claims would have passed.
            decision = Decision(
                answered=False,
                kind="agent",
                accepted=decision.accepted,
                reasons=[episode.refusal_reason, *decision.reasons],
            )
        episode.traces.append(
            StepTrace(
                step=len(episode.traces) + 1,
                query="final check",
                action_taken=outcome_text(decision),
            )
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
        attempts: list[dict[str, Any]] = []
        decomposition, calls = decompose(self.llm, question, env.tickers(), record=attempts)
        if decomposition is None:
            return not_understood_result(self.mode, question, sample_id, attempts, calls, started)

        if self.config.strong_refusal:
            missing = unavailable_slots(decomposition, env)
            if missing:
                decision = Decision(answered=False, kind="strong", reasons=missing)
                traces = [slots_trace(decomposition)]
                return refusal_result(self.mode, question, sample_id, decision, traces, calls, started)

        rollout = self.rollout(question, decomposition, env)
        return build_result(
            self.mode,
            question,
            sample_id,
            rollout.decision,
            rollout.episode,
            [slots_trace(decomposition), *rollout.episode.traces],
            calls + rollout.llm_calls,
            started,
        )
