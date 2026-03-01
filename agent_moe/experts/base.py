"""Base expert contracts and registry helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import ast
import re
import time
from typing import Any

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ToolCall
from agent_moe.tools.llm_client import UnifiedLLMClient
from agent_moe.tools.sandbox import PythonSandbox
from agent_moe.tools.search import WebSearchTool


class BaseExpert(ABC):
    """Abstract base class shared by all experts."""

    name: str
    description: str

    def __init__(
        self,
        llm_client: UnifiedLLMClient,
        search_tool: WebSearchTool,
        sandbox: PythonSandbox,
    ) -> None:
        self.llm_client = llm_client
        self.search_tool = search_tool
        self.sandbox = sandbox

    @abstractmethod
    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a structured expert response."""

    def _metadata(
        self,
        started_at: float,
        model_name: str,
        estimated_cost: float,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata = {
            "tokens": 0,
            "latency": time.perf_counter() - started_at,
            "model": model_name,
            "estimated_cost": estimated_cost,
        }
        if extra:
            metadata.update(extra)
        return metadata

    def _llm_answer(self, state: AgentState, system_prompt: str, user_prompt: str) -> ExpertOutput:
        started_at = time.perf_counter()
        response = self.llm_client.generate_text(system_prompt=system_prompt, user_prompt=user_prompt)
        return ExpertOutput(
            expert_name=self.name,
            final_answer=response.text.strip(),
            scratchpad=None,
            observations=[],
            metadata={
                "tokens": response.prompt_tokens + response.completion_tokens,
                "latency": response.latency_seconds,
                "model": response.model_name,
                "estimated_cost": response.estimated_cost,
            },
        )

    def _direct_answer(self, text: str, started_at: float, extra: dict[str, Any] | None = None) -> ExpertOutput:
        return ExpertOutput(
            expert_name=self.name,
            final_answer=text.strip(),
            scratchpad=None,
            observations=[],
            metadata=self._metadata(started_at, model_name="heuristic", estimated_cost=0.0, extra=extra),
        )

    def _solve_simple_math(self, query: str) -> str | None:
        expression = self._extract_expression(query)
        if expression is None:
            return None
        try:
            value = _safe_eval(expression)
        except Exception:
            return None
        if float(value).is_integer():
            return str(int(value))
        return str(round(float(value), 6))

    def _extract_expression(self, query: str) -> str | None:
        match = re.search(r"(-?\d+(?:\s*[\+\-\*/]\s*-?\d+)+(?:\s*[\+\-\*/]\s*-?\d+)*)", query)
        if match is None:
            return None
        expression = match.group(1)
        return expression.replace(" ", "")


def _safe_eval(expression: str) -> float:
    """Evaluate a basic arithmetic expression without using eval()."""

    allowed_binops: dict[type[ast.operator], Any] = {
        ast.Add: lambda a, b: a + b,
        ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: a**b,
    }
    allowed_unary: dict[type[ast.unaryop], Any] = {
        ast.UAdd: lambda a: a,
        ast.USub: lambda a: -a,
    }

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in allowed_binops:
            return allowed_binops[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in allowed_unary:
            return allowed_unary[type(node.op)](visit(node.operand))
        raise ValueError(f"Unsupported arithmetic expression: {expression}")

    tree = ast.parse(expression, mode="eval")
    return visit(tree)


def build_expert_pool(
    config: ExpertConfig,
    llm_client: UnifiedLLMClient,
    search_tool: WebSearchTool,
    sandbox: PythonSandbox,
) -> dict[str, BaseExpert]:
    """Construct the configured expert registry."""

    from agent_moe.experts.codetesting import CodeTestingExpert
    from agent_moe.experts.cot import CoTExpert
    from agent_moe.experts.debate import DebateExpert
    from agent_moe.experts.early_exit import EarlyExitExpert
    from agent_moe.experts.ensemble import EnsembleExpert
    from agent_moe.experts.react import ReActExpert
    from agent_moe.experts.reflexion import ReflexionExpert
    from agent_moe.experts.websearch import WebSearchExpert

    registry: dict[str, BaseExpert] = {
        "cot": CoTExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "debate": DebateExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "react": ReActExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "reflexion": ReflexionExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "websearch": WebSearchExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "codetesting": CodeTestingExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "early_exit": EarlyExitExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
        "ensemble": EnsembleExpert(llm_client=llm_client, search_tool=search_tool, sandbox=sandbox),
    }
    return {name: registry[name] for name in config.expert_names if name in registry}
