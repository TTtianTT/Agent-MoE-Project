"""Short-answer expert."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput
from agent_moe.experts.base import BaseExpert


class EarlyExitExpert(BaseExpert):
    """Low-cost expert that returns a direct answer quickly."""

    name = "early_exit"
    description = "Fast direct-answer expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        math_answer = self._solve_simple_math(state.query)
        if math_answer is not None:
            return self._direct_answer(math_answer, started_at, extra={"fast_path": "arithmetic"})
        answer = state.query.strip().splitlines()[0][:120]
        return self._direct_answer(answer, started_at, extra={"fast_path": "echo"})
