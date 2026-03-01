"""Code execution expert."""

from __future__ import annotations

import re
import time

from agent_moe.core.types import AgentState, ExpertOutput, ToolCall
from agent_moe.experts.base import BaseExpert


class CodeTestingExpert(BaseExpert):
    """Expert that runs bounded Python snippets inside the sandbox."""

    name = "codetesting"
    description = "Code execution and verification expert."

    def generate(self, state: AgentState) -> ExpertOutput:
        started_at = time.perf_counter()
        expression = self._extract_expression(state.query)
        code = self._extract_code_block(state.query)
        if code is None and expression is not None:
            code = f"print({expression})"
        if code is None:
            return ExpertOutput(
                expert_name=self.name,
                final_answer="",
                scratchpad=None,
                tool_calls=[],
                observations=[],
                metadata=self._metadata(started_at, "sandbox", 0.0),
                error="No executable code or arithmetic expression found in the query.",
            )

        result = self.sandbox.execute(code)
        tool_call = ToolCall(
            tool_name="python_sandbox",
            arguments=code,
            output=result.stdout or result.stderr,
            success=result.exit_code == 0 and not result.timed_out,
            latency_seconds=result.duration_seconds,
            metadata={"exit_code": result.exit_code, "timed_out": result.timed_out},
        )
        final_answer = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        return ExpertOutput(
            expert_name=self.name,
            final_answer=final_answer,
            scratchpad="Executed candidate code in the sandbox.",
            tool_calls=[tool_call],
            observations=[result.stdout.strip(), result.stderr.strip()],
            metadata=self._metadata(started_at, "sandbox", 0.0, {"exit_code": result.exit_code}),
            error=None if tool_call.success else result.stderr.strip() or "Sandbox execution failed.",
        )

    def _extract_code_block(self, query: str) -> str | None:
        match = re.search(r"```(?:python)?\n(.*?)```", query, flags=re.DOTALL)
        if match is None:
            return None
        return match.group(1).strip()
