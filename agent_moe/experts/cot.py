"""Chain-of-thought inspired expert."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput
from agent_moe.experts.base import BaseExpert


class CoTExpert(BaseExpert):
    """Reasoning-first expert with a heuristic arithmetic fallback."""

    name = "cot"
    description = "Structured reasoning expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        math_answer = self._solve_simple_math(state.query)
        if math_answer is not None:
            return ExpertOutput(
                expert_name=self.name,
                final_answer=math_answer,
                scratchpad=f"Detected arithmetic pattern and solved directly: {math_answer}",
                observations=[],
                metadata=self._metadata(started_at, "heuristic", 0.0),
            )
        return self._llm_answer(
            state=state,
            system_prompt="You are a careful reasoning expert. Produce a concise final answer.",
            user_prompt=f"Question:\n{state.query}\n\nScratchpad:\n{state.scratchpad}\n\nFinal answer:",
        )
