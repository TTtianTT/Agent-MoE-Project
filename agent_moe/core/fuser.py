"""LLM-based fusion for multi-expert outputs."""

from __future__ import annotations

from agent_moe.core.types import AgentState, ExpertOutput, RouteDecision
from agent_moe.tools.llm_client import UnifiedLLMClient


class LLMFuser:
    """Fuse multiple expert outputs into a single answer candidate."""

    def __init__(self, llm_client: UnifiedLLMClient) -> None:
        self.llm_client = llm_client

    def fuse(
        self,
        state: AgentState,
        expert_outputs: list[ExpertOutput],
        route_decision: RouteDecision,
    ) -> ExpertOutput:
        """Fuse Top-K expert outputs, or fall back to the best routed answer."""

        successful = [
            output
            for output in expert_outputs
            if output.final_answer.strip() and output.error is None
        ]
        if len(successful) <= 1:
            return successful[0] if successful else self._fallback(expert_outputs, route_decision)

        prompt_lines = [
            f"Question: {state.query}",
            "Synthesize the best final answer from the expert candidates below.",
        ]
        for expert_name, prob, output in zip(
            route_decision.topk_expert_names,
            route_decision.topk_probs,
            expert_outputs,
        ):
            prompt_lines.append(f"Expert: {expert_name}")
            prompt_lines.append(f"Routing probability: {prob:.4f}")
            prompt_lines.append(f"Expert answer: {output.final_answer}")
            if output.observations:
                prompt_lines.append(f"Observations: {' | '.join(output.observations[:3])}")
            if output.error:
                prompt_lines.append(f"Error: {output.error}")
            prompt_lines.append("")

        response = self.llm_client.generate_text(
            system_prompt="You are an answer fuser. Choose or synthesize the strongest concise answer.",
            user_prompt="\n".join(prompt_lines),
        )
        fused_text = response.text.strip()
        if not fused_text:
            return self._fallback(expert_outputs, route_decision)

        return ExpertOutput(
            expert_name="fuser",
            final_answer=fused_text,
            scratchpad="Fused multiple expert outputs into a single answer.",
            tool_calls=[call for output in expert_outputs for call in output.tool_calls],
            observations=[obs for output in expert_outputs for obs in output.observations],
            metadata={
                "tokens": response.prompt_tokens + response.completion_tokens,
                "latency": response.latency_seconds,
                "model": response.model_name,
                "estimated_cost": response.estimated_cost,
                "source_experts": route_decision.topk_expert_names,
            },
        )

    def _fallback(self, expert_outputs: list[ExpertOutput], route_decision: RouteDecision) -> ExpertOutput:
        for output in expert_outputs:
            if output.error is None and output.final_answer.strip():
                return output
        return expert_outputs[0]
