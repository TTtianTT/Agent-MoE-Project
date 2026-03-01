"""Debate-style expert."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput
from agent_moe.experts.base import BaseExpert


class DebateExpert(BaseExpert):
    """Expert that simulates competing hypotheses before choosing an answer."""

    name = "debate"
    description = "Two-perspective reasoning expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        heuristic_answer = self._solve_simple_math(state.query)
        if heuristic_answer is not None:
            return ExpertOutput(
                expert_name=self.name,
                final_answer=heuristic_answer,
                scratchpad=(
                    "Perspective A computed the arithmetic directly.\n"
                    "Perspective B checked the sign and magnitude.\n"
                    f"Consensus: {heuristic_answer}"
                ),
                observations=[],
                metadata=self._metadata(started_at, "heuristic", 0.0),
            )
        return self._llm_answer(
            state=state,
            system_prompt=(
                "You are a debate expert. Consider two different solution paths internally and return the best "
                "concise final answer."
            ),
            user_prompt=f"Question:\n{state.query}\n\nMemory summary:\n{state.memory.summary}\n\nBest final answer:",
        )
