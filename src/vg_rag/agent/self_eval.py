"""Self-Eval Search: the VG-RAG loop with the LLM as its own judge.

Everything is VG-RAG's: slots, actions, candidates per step, feedback sentences, stop rules,
index and settings. The one difference is who judges a proposed claim while the agent works.
VG-RAG runs the six rule checks, which cost no LLM call. Here the LLM is asked whether the
claim is correct and fully supported by its page and, if not, what is missing. Its answer
takes the place of the checks (g and F in the proposal's notation).

Two consequences follow, and both are the point of the comparison:
- every judgment is an LLM call and is paid from the same budget of 19 calls, so fewer
  steps fit;
- the loop stops when the LLM believes every slot is verified, but the answer must still
  pass the rule checks in the final check, like every other multi-step method.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.verifier.claim_checks import Claim, ClaimVerdict, Slot, SourcePage, declared_unit

from .environment import Environment
from .guided import vg_rag_config
from .loop import AgentConfig, AgentPipeline

JUDGE_SYSTEM = (
    "You review figures taken from company reports. "
    "Reply with one JSON object and nothing else."
)

# The problems the judge may name. They are the content checks of the rule verifier, so a
# named problem turns into the same fixed feedback sentence as in VG-RAG.
PROBLEMS: dict[str, str] = {
    "quote": "the quote is not on the page word for word",
    "num": "the value, in its unit, is not a number written in the quote",
    "ent": "the page belongs to a different company than the slot asks for",
    "per": "the figure belongs to a different period than the slot asks for",
    "scope": "the report scope of the page (consolidated or separate) is not the slot's scope",
}


def build_judge_prompt(claim: Claim, slot: Slot, page: SourcePage | None, page_chars: int) -> str:
    """The question put to the LLM about one claim."""
    lines = [
        "A figure was proposed for one slot of a question. Is the claim correct and fully "
        "supported by the page it cites? If not, what is missing?",
        "",
        f"Slot {slot.slot_id}: {slot.metric} | company {slot.ticker} | period {slot.period} | "
        f"scope {slot.scope}",
        f"Claim: {claim.value:g} {claim.unit or ''}".rstrip(),
        f'Quote: "{claim.quote}"',
        "",
    ]
    if page is None:
        lines.append("Cited page: (not available)")
    else:
        unit = declared_unit(page)
        header = [page.ticker or "?", page.period or "?", page.scope or "?"]
        if unit:
            header.append(f"unit: {unit}")
        lines += [f"Cited page [{' | '.join(header)}]:", page.text[:page_chars]]
    lines += ["", "Name every problem you find, using only these names:"]
    lines += [f'- "{name}": {meaning}' for name, meaning in PROBLEMS.items()]
    lines.append(
        'Reply with {"missing": [<names>]}. An empty list means the claim is correct and '
        "fully supported."
    )
    return "\n".join(lines)


def verdict_from_reply(reply: Any, page: SourcePage | None) -> ClaimVerdict:
    """Turn the LLM's answer into the same six yes/no answers the rule verifier gives.

    A problem the judge names fails that check. A reply that cannot be read, or that names
    a problem outside the list, verifies nothing: every content check counts as failed.
    The time check is not a matter of opinion: the tools only return pages that exist at
    the question date, so it passes whenever the cited page was found.
    """
    missing = reply.get("missing") if isinstance(reply, dict) else None
    named = set(PROBLEMS)
    if isinstance(missing, list):
        given = {str(item).strip().lower() for item in missing}
        if given <= set(PROBLEMS):
            named = given
    checks = {"time": page is not None}
    checks.update({name: name not in named for name in PROBLEMS})
    return ClaimVerdict(checks=checks)


class LLMJudge:
    """Judges a claim by asking the LLM. One call per claim."""

    cost = 1  # LLM calls per judged claim; the loop pays them from the question's budget

    def __init__(self, llm: LLMClientProtocol, page_chars: int = 6000) -> None:
        self.llm = llm
        self.page_chars = page_chars

    def __call__(
        self, claim: Claim, slot: Slot, page: SourcePage | None, tau: date | None
    ) -> ClaimVerdict:
        reply = self.llm.generate_json(
            user_prompt=build_judge_prompt(claim, slot, page, self.page_chars),
            system_prompt=JUDGE_SYSTEM,
        )
        return verdict_from_reply(reply, page)


class SelfEvalSearchPipeline(AgentPipeline):
    """Self-Eval Search. The loop and the settings are VG-RAG's; only the judge differs."""

    mode = "self_eval"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: AgentConfig | None = None,
    ) -> None:
        config = config or vg_rag_config()
        super().__init__(
            llm, environment_factory, config, judge=LLMJudge(llm, page_chars=config.open_chars)
        )
