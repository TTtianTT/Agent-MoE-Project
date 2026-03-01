"""Reflexion-style expert."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput
from agent_moe.experts.base import BaseExpert


class ReflexionExpert(BaseExpert):
    """Expert that revises the latest answer attempt."""

    name = "reflexion"
    description = "Self-reflective revision expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        previous_answer = ""
        if state.trajectory and state.trajectory[-1].chosen_output is not None:
            previous_answer = state.trajectory[-1].chosen_output.final_answer

        heuristic_answer = self._solve_simple_math(state.query)
        if heuristic_answer is not None:
            return ExpertOutput(
                expert_name=self.name,
                final_answer=heuristic_answer,
                scratchpad=f"Reflected on previous answer '{previous_answer}' and recomputed arithmetic.",
                observations=[],
                metadata=self._metadata(started_at, "heuristic", 0.0),
            )

        return self._llm_answer(
            state=state,
            system_prompt="You are a reflexion expert. Improve the prior answer if it looks weak.",
            user_prompt=(
                f"Question:\n{state.query}\n\nPrevious answer:\n{previous_answer or 'None'}\n\n"
                f"Memory summary:\n{state.memory.summary}\n\nImproved final answer:"
            ),
        )
