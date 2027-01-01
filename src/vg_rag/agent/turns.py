"""Turn-level baselines on the slots and the six checks: Single-pass RAG and Retry-on-Reject.

A pass is one turn in the proposal's sense: one retrieval followed by one generation.
- Single-pass RAG + Verifier: one pass, then the final check. This is equation 1 of the
  proposal: E = R(q, D_tau; k), C = G(q, E), A = {c in C : V(c) = 1}.
- Single-pass RAG: the same pass with the final check switched off.
- Retry-on-Reject: when the final check rejects a pass, the whole pass is run again with the
  reasons for the rejection. The LLM writes a new search, the program retrieves, and the LLM
  writes the claims again, until the answer is accepted or the calls run out.

These methods use the same slots, the same claim format, the same six checks and the same
acceptance rule as ReAct and VG-RAG. What differs is when the verifier's result reaches the
LLM: never (single pass), after a complete pass (Retry-on-Reject), or after every action
(VG-RAG).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date
from typing import Any

from pydantic import BaseModel

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.schemas import RAGResult, StepTrace
from vg_rag.verifier.claim_checks import Claim, verify_claim

from .environment import Environment
from .loop import (
    CLAIM_RULES,
    AgentConfig,
    Candidate,
    Decision,
    Episode,
    answer_decision,
    build_result,
    decide,
    execute,
    feedback_block,
    not_understood_result,
    outcome_text,
    page_header,
    page_id,
    prepare,
    render_slots,
    shown_claims,
    slot_values,
    slots_trace,
    snippet,
)
from .slots import Decomposition, decompose

TURN_SYSTEM = (
    "You are a careful financial analyst. You read the pages you are given and report "
    "figures from them. Reply with one JSON object and nothing else."
)

READ_HELP = (
    "Write one claim for EACH lookup slot that still needs a figure, all of them in this one "
    "reply, using only the pages above. The program computes the derived slots.\n"
    f"{CLAIM_RULES}"
)

_CLAIM_SHAPE = (
    '{{"slot": "{slot_id}", "value": <number>, "unit": "<unit of that number>", '
    '"quote": "<text copied from the page>", "page": "<page ref>"}}'
)

SEARCH_HELP = (
    "Write ONE new search that can find the figures still missing. The three filters are "
    "optional; write them as the slot writes them.\n"
    'Reply with {"query": "<search words>", "ticker": "<optional>", "period": "<optional>", '
    '"scope": "<optional>"}.'
)

RETRY_COST = 2  # LLM calls of one retry: one writes the new search, one writes the claims

# How a claim is recorded. With the final check on, each claim is checked by the rules as it
# is recorded, with the same function the final check uses.
CHECKED = AgentConfig(feedback=True)
UNCHECKED = AgentConfig()


class TurnConfig(BaseModel):
    """Settings of the turn-level methods. The defaults are the single pass."""

    max_passes: int = 1  # 1 = single pass; more = run again when the final check rejects
    final_check: bool = True  # False: the claims are taken as written
    call_budget: int | None = None  # cap on LLM calls after the slot call
    screen_chars: int = 9000  # page text one prompt may show, shared by the pages found


def retry_config(call_budget: int = 18, screen_chars: int = 9000) -> TurnConfig:
    """Retry-on-Reject inside the budget of the multi-step methods.

    After the slot call 18 calls are left (B = 19). The first pass costs 1 and every retry
    costs 2, so 9 passes fit: 1 + 8 x 2 = 17 calls.
    """
    return TurnConfig(
        max_passes=1 + max(0, call_budget - 1) // RETRY_COST,
        call_budget=call_budget,
        screen_chars=screen_chars,
    )


def unchecked_decision(decomposition: Decomposition, claims: dict[str, list[Claim]]) -> Decision:
    """Without the final check: the first claim written for each slot is taken as it is."""
    chosen = {slot_id: items[0] for slot_id, items in claims.items() if items}
    values = slot_values(decomposition, chosen)
    if decomposition.answer_slot in values:
        return answer_decision(decomposition, chosen, values)
    reasons = [
        f"{slot.slot_id}: no claim was proposed"
        for slot in decomposition.slots
        if not slot.is_derived and slot.slot_id not in chosen
    ]
    reasons = reasons or [f"{decomposition.answer_slot}: cannot be computed from its operands"]
    return Decision(answered=False, kind="weak", accepted=chosen, reasons=reasons)


def _head(question: str, episode: Episode, record: AgentConfig, reasons: list[str]) -> list[str]:
    """The part both prompts share: question, slots and, on a retry, why the pass was rejected."""
    lines = [f"Question: {question}"]
    if episode.env.tau is not None:
        lines.append(
            f"Question date: {episode.env.tau.isoformat()}. "
            "Only reports published on or before this date exist."
        )
    lines += ["", "Slots (the figures needed):", *render_slots(episode, record)]
    if reasons:
        lines += ["", "The last pass was rejected by the final check: " + "; ".join(reasons)]
        notes = feedback_block(episode)
        if notes:
            lines += ["Verifier feedback (fixed rules, no model wrote this):", *notes]
        lines.append("Here the only next move is a new search followed by new claims.")
    return lines


def open_lookup_slots(episode: Episode, record: AgentConfig) -> list[str]:
    """Ids of the lookup slots that have no figure yet, in the order the model declared them."""
    done = shown_claims(episode, record)
    lookups = [slot.slot_id for slot in episode.decomposition.slots if not slot.is_derived]
    return [slot_id for slot_id in lookups if slot_id not in done] or lookups


def reply_shape(slot_ids: list[str]) -> str:
    """The reply the reading prompt asks for, with one line for every slot still open.

    Seen with qwen3:4b on the 52 numeric FinanceBench questions: asked in one sentence for
    {"claims": [...]}, it wrote a single bare claim for the first slot in 48 of 48 replies,
    so a question that needs two figures could never be answered in one pass. Writing the
    list out, one line per open slot, shows that all of them belong in the same reply. The
    program writes only the slot ids, which come from the model's own slot list; every
    figure, quote and page is still the model's.
    """
    entries = ",\n".join("  " + _CLAIM_SHAPE.format(slot_id=slot_id) for slot_id in slot_ids)
    return (
        'Reply with ONE JSON object whose only key is "claims": a list with one claim for '
        "each slot below.\n"
        '{"claims": [\n' + entries + "\n]}\n"
        "Leave a slot out of the list when the pages do not show its figure. An empty list "
        "means the pages show none of the figures."
    )


def build_read_prompt(
    question: str, episode: Episode, record: AgentConfig, reasons: list[str], screen_chars: int
) -> str:
    """The generation prompt of one pass: the pages found, and the claims to write."""
    lines = _head(question, episode, record, reasons)
    lines += ["", "Pages found:"]
    if not episode.view:
        lines.append("(the search returned no page)")
    share = screen_chars // max(1, len(episode.view))
    for page in episode.view:
        lines += [
            page_header(episode, page, record),
            snippet(page.text, episode.last_query, share),
            "",
        ]
    lines += ["", READ_HELP, reply_shape(open_lookup_slots(episode, record))]
    return "\n".join(lines)


def build_search_prompt(
    question: str, episode: Episode, record: AgentConfig, reasons: list[str]
) -> str:
    """The prompt that asks for the search of the next pass, after a rejection."""
    lines = _head(question, episode, record, reasons)
    lines += ["", "Searches so far:", *episode.history, "", SEARCH_HELP]
    return "\n".join(lines)


def claim_items(reply: Any) -> list[dict[str, Any]]:
    """The claims in one LLM reply. Anything that is not a JSON object is dropped."""
    if not isinstance(reply, dict):
        return []
    items = reply.get("claims")
    if not isinstance(items, list):
        items = [reply] if "slot" in reply else []
    return [item for item in items if isinstance(item, dict)]


class TurnPipeline:
    """Runs passes until the answer is accepted or the passes run out."""

    mode = "turn"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: TurnConfig | None = None,
    ) -> None:
        self.llm = llm
        self.environment_factory = environment_factory
        self.config = config or TurnConfig()
        self.record = CHECKED if self.config.final_check else UNCHECKED

    def _pass(
        self, question: str, episode: Episode, search: Candidate, number: int, reasons: list[str]
    ) -> None:
        """One pass: retrieve, then one LLM call that writes the claims."""
        pages_before = len(episode.pages)
        line, _ = execute(search, episode, self.record, verify_claim)
        episode.history.append(f"{number}. {line}")
        used = {"query": search.query, **{k: v for k, v in search.filters.items() if v}}
        episode.traces.append(
            StepTrace(
                step=len(episode.traces) + 1,
                query=json.dumps(used, ensure_ascii=False),
                retrieved_chunk_ids=[page_id(page) for page in episode.pages[pages_before:]],
                action_taken=f"PASS {number} | {line}",
            )
        )

        prompt = build_read_prompt(question, episode, self.record, reasons, self.config.screen_chars)
        reply = self.llm.generate_json(user_prompt=prompt, system_prompt=TURN_SYSTEM)
        lines = [
            execute(
                prepare({**item, "action": "PROPOSE"}, episode, self.record),
                episode,
                self.record,
                verify_claim,
            )[0]
            for item in claim_items(reply)
        ]
        logged = "; ".join(lines) or "no claim was written"
        if self.config.final_check:
            logged += f" | phi {episode.phi():.2f}"
        episode.traces.append(
            StepTrace(
                step=len(episode.traces) + 1,
                query=json.dumps(reply, ensure_ascii=False, default=str)[:1200],
                action_taken=f"PASS {number} | {logged}",
            )
        )

    def _new_search(self, question: str, episode: Episode, reasons: list[str]) -> Candidate:
        """One LLM call: the search of the next pass, written after seeing the reasons."""
        reply = self.llm.generate_json(
            user_prompt=build_search_prompt(question, episode, self.record, reasons),
            system_prompt=TURN_SYSTEM,
        )
        payload = reply if isinstance(reply, dict) else {}
        candidate = prepare({**payload, "action": "SEARCH"}, episode, self.record)
        if candidate.problem is not None:  # no usable search: ask the question again
            return Candidate("SEARCH", query=question)
        return candidate

    def run(
        self,
        question: str,
        sample_id: str = "",
        tau: date | None = None,
        **_: Any,
    ) -> RAGResult:
        started = time.perf_counter()
        config = self.config
        env = self.environment_factory(tau)
        attempts: list[dict[str, Any]] = []
        decomposition, calls = decompose(self.llm, question, env.tickers(), record=attempts)
        if decomposition is None:
            return not_understood_result(self.mode, question, sample_id, attempts, calls, started)

        episode = Episode(decomposition=decomposition, env=env)
        search = Candidate("SEARCH", query=question)  # the first pass searches with the question
        reasons: list[str] = []
        passes = used = 0
        while True:
            passes += 1
            self._pass(question, episode, search, passes, reasons)
            used += 1
            if config.final_check:
                decision = decide(decomposition, episode.claims, env)
            else:
                decision = unchecked_decision(decomposition, episode.claims)
            reasons = decision.reasons
            no_calls = config.call_budget is not None and used + RETRY_COST > config.call_budget
            if decision.answered or passes >= config.max_passes or no_calls:
                break
            search = self._new_search(question, episode, reasons)
            used += 1

        episode.traces.append(
            StepTrace(
                step=len(episode.traces) + 1,
                query="final check" if config.final_check else "no final check",
                action_taken=outcome_text(decision),
            )
        )
        return build_result(
            self.mode,
            question,
            sample_id,
            decision,
            episode,
            [slots_trace(decomposition), *episode.traces],
            calls + used,
            started,
        )


class SinglePassPipeline(TurnPipeline):
    """Single-pass RAG on the slots: one retrieval, one generation, then the final check."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        final_check: bool = True,
        screen_chars: int = 9000,
    ) -> None:
        config = TurnConfig(max_passes=1, final_check=final_check, screen_chars=screen_chars)
        super().__init__(llm, environment_factory, config)
        self.mode = "single_pass_checked" if final_check else "single_pass_unchecked"


class RetryOnRejectPipeline(TurnPipeline):
    """Retry-on-Reject: the single pass, run again with the reasons whenever it is rejected."""

    mode = "retry_on_reject"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: TurnConfig | None = None,
    ) -> None:
        super().__init__(llm, environment_factory, config or retry_config())
