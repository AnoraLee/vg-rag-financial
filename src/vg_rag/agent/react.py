"""ReAct: the agent loop with no evaluator.

One candidate action per step, no feedback after PROPOSE, and the agent ends the episode
itself with ANSWER or REFUSE. The six checks run once, at the end. With the default 18
steps it spends at most 1 + 18 = 19 LLM calls, the same budget as VG-RAG.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

from vg_rag.llm.client import LLMClientProtocol

from .environment import Environment
from .loop import REFUSED_TEXT, AgentConfig, AgentPipeline

__all__ = ["REFUSED_TEXT", "ReActPipeline"]


class ReActPipeline(AgentPipeline):
    """Multi-step search with the six actions; the verifier is used only for the final check."""

    mode = "react"

    def __init__(
        self,
        llm: LLMClientProtocol,
        environment_factory: Callable[[date | None], Environment],
        config: AgentConfig | None = None,
    ) -> None:
        super().__init__(llm, environment_factory, config or AgentConfig())
