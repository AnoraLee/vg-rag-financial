"""Multi-rollout Voting: several independent ReAct rollouts, then a vote on the answer value.

The question is turned into slots once. Each rollout then works alone, with sampling on so
that the rollouts differ, and goes through the same final check as ReAct. Rollouts that
ended in an answer vote with their value; the value with the most votes wins. If no rollout
answered, the system refuses. Nothing compares or scores the rollouts except the vote count.
"""

from __future__ import annotations

import time
from datetime import date
from typing import Any

from vg_rag.eval.metrics import numerical_match
from vg_rag.schemas import RAGResult, StepTrace

from .react import Decision, ReActPipeline, Rollout, build_result, slots_trace
from .slots import decompose


def vote(values: list[float]) -> tuple[int, int]:
    """Plurality vote. Returns (index of the first rollout holding the winning value, its votes).

    Two values are the same vote when the scorer would call them equal. On a tie the value
    that appeared first wins.
    """
    groups: list[list[int]] = []
    for index, value in enumerate(values):
        for group in groups:
            if numerical_match(value, values[group[0]]):
                group.append(index)
                break
        else:
            groups.append([index])
    winner = max(groups, key=lambda group: (len(group), -group[0]))
    return winner[0], len(winner)


class MultiRolloutVotingPipeline:
    """`rollouts` ReAct rollouts on shared slots, majority vote on the final value."""

    def __init__(self, react: ReActPipeline, rollouts: int = 3, temperature: float = 0.7) -> None:
        self.react = react
        self.rollouts = max(1, rollouts)
        self.temperature = temperature

    def run(
        self,
        question: str,
        sample_id: str = "",
        tau: date | None = None,
        **_: Any,
    ) -> RAGResult:
        started = time.perf_counter()
        first_env = self.react.environment_factory(tau)
        decomposition, calls = decompose(self.react.llm, question, first_env.tickers())
        if decomposition is None:
            trace = StepTrace(step=1, query="slots", action_taken="refused: question not understood")
            refusal = Decision(answered=False, reasons=["question not understood"])
            return build_result("voting", question, sample_id, refusal, None, [trace], calls, started)

        finished: list[Rollout] = []
        for index in range(self.rollouts):
            env = first_env if index == 0 else self.react.environment_factory(tau)
            finished.append(
                self.react.rollout(question, decomposition, env, temperature=self.temperature)
            )
        calls += sum(rollout.llm_calls for rollout in finished)

        voters = [
            rollout
            for rollout in finished
            if rollout.decision.answered and rollout.decision.value is not None
        ]
        if not voters:
            chosen, tally = finished[0], f"VOTE: 0 of {len(finished)} rollouts answered -> refuse"
        else:
            index, votes = vote([float(rollout.decision.value) for rollout in voters])
            chosen = voters[index]
            tally = (
                f"VOTE: {len(voters)} of {len(finished)} rollouts answered; "
                f"{chosen.decision.value:g} wins with {votes} vote(s)"
            )
        traces = [slots_trace(decomposition), *chosen.episode.traces]
        traces.append(StepTrace(step=len(traces) + 1, query="vote", action_taken=tally))
        return build_result(
            "voting", question, sample_id, chosen.decision, chosen.episode, traces, calls, started
        )
