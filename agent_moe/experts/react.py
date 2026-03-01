"""ReAct-style expert with optional tool use."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput, ToolCall
from agent_moe.experts.base import BaseExpert


class ReActExpert(BaseExpert):
    """Reasoning and acting expert with bounded tool use."""

    name = "react"
    description = "Tool-using reasoning expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        tool_calls: list[ToolCall] = []
        observations: list[str] = []

        math_answer = self._solve_simple_math(state.query)
        if math_answer is not None:
            observations.append(f"Arithmetic shortcut produced {math_answer}.")
            return ExpertOutput(
                expert_name=self.name,
                final_answer=math_answer,
                scratchpad="Observed a directly computable arithmetic expression.",
                tool_calls=tool_calls,
                observations=observations,
                metadata=self._metadata(started_at, "heuristic", 0.0),
            )

        if self.search_tool.config.enabled:
            results = self.search_tool.search(state.query)
            tool_calls.append(
                ToolCall(
                    tool_name="web_search",
                    arguments=state.query,
                    output="\n".join(result.snippet for result in results),
                    success=True,
                    metadata={"num_results": len(results)},
                )
            )
            observations.extend(result.snippet for result in results)

        output = self._llm_answer(
            state=state,
            system_prompt="You are a ReAct expert. Use available observations and return a concise answer.",
            user_prompt=(
                f"Question:\n{state.query}\n\nObservations:\n"
                + ("\n".join(observations) if observations else "No external observations available.")
                + "\n\nFinal answer:"
            ),
        )
        output.tool_calls = tool_calls
        output.observations = observations
        return output
