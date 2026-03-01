"""Simple ensemble expert."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput
from agent_moe.experts.base import BaseExpert


class EnsembleExpert(BaseExpert):
    """Expert that summarizes available state and memory signals."""

    name = "ensemble"
    description = "Heuristic ensembling expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        parts: list[str] = []
        if state.memory.summary:
            parts.append(state.memory.summary)
        if state.memory.items:
            parts.extend(item.content for item in state.memory.items[:2])
        if not parts:
            heuristic = self._solve_simple_math(state.query)
            if heuristic is not None:
                parts.append(heuristic)
            else:
                parts.append(state.query[:160])
        final_answer = " | ".join(part.strip() for part in parts if part.strip())
        return ExpertOutput(
            expert_name=self.name,
            final_answer=final_answer,
            scratchpad="Aggregated memory and prior context into a single answer candidate.",
            observations=[],
            metadata=self._metadata(started_at, "heuristic", 0.0),
        )
