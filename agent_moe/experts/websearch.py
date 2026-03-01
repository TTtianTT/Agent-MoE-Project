"""Web-search expert."""

from __future__ import annotations

import time

from agent_moe.core.types import AgentState, ExpertOutput, ToolCall
from agent_moe.experts.base import BaseExpert


class WebSearchExpert(BaseExpert):
    """Expert that delegates to the optional web-search tool."""

    name = "websearch"
    description = "Search-backed evidence gathering expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        if not self.search_tool.config.enabled:
            return ExpertOutput(
                expert_name=self.name,
                final_answer="",
                scratchpad=None,
                tool_calls=[],
                observations=[],
                metadata=self._metadata(started_at, "disabled", 0.0, {"enabled": False}),
                error="Web search is disabled by configuration.",
            )

        results = self.search_tool.search(state.query)
        tool_calls = [
            ToolCall(
                tool_name="web_search",
                arguments=state.query,
                output="\n".join(result.snippet for result in results),
                success=True,
                metadata={"num_results": len(results)},
            )
        ]
        observations = [f"{result.title}: {result.snippet}" for result in results]
        final_answer = observations[0] if observations else ""
        return ExpertOutput(
            expert_name=self.name,
            final_answer=final_answer,
            scratchpad="Collected evidence from web search.",
            tool_calls=tool_calls,
            observations=observations,
            metadata=self._metadata(started_at, "search", 0.0, {"num_results": len(results)}),
            error=None if observations else "No search results returned.",
        )
