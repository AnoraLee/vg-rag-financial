"""VG-RAG: the agent loop guided by the verifier at every step.

Same slots, same six actions, same final check and same budget as ReAct. The difference is
that the six rule checks run after every PROPOSE, and their result is used in three ways:
1. feedback: the failed checks come back to the agent as fixed sentences, and pages on
   screen are labelled with the open slots they can serve;
2. selection: the LLM writes N candidate actions per step and the one with the highest Phi
   of the next state is carried out (the first one on a tie);
3. stopping: the system answers as soon as Phi = 1, refuses at once when the index has no
   document for a slot (strong refusal), and refuses when the steps run out (weak refusal).
No model is trained and no LLM call is spent on judging: 1 + T x N = 1 + 6 x 3 = 19 calls.
The setting carries that cap (`call_budget`), so a method that reuses it with an LLM as
the judge has to pay for its judging inside the same 19 calls.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from vg_rag.llm.client import LLMClientProtocol

from .environment import Environment
from .loop import AgentConfig, AgentPipeline


def vg_rag_config(
    max_steps: int = 6,
    candidates: int = 3,
    candidate_temperature: float = 0.7,
    feedback: bool = True,
    tag_pages: bool = True,
    strong_refusal: bool = True,
) -> AgentConfig:
    """The proposal's setting (T = 6, N = 3). Turn one switch off to get an ablation."""
    return AgentConfig(
        max_steps=max_steps,
        candidates=candidates,
        candidate_temperature=candidate_temperature,
        feedback=feedback,
        tag_pages=tag_pages,
        strong_refusal=strong_refusal,
        stop_at_phi=True,
        call_budget=max_steps * candidates,
    )


class VerifierGuidedPipeline(AgentPipeline):
    """VG-RAG. The loop is `AgentPipeline`; this class only fixes its name and its settings."""

    mode = "verifier_guided"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(llm, environment_factory, config or vg_rag_config())
