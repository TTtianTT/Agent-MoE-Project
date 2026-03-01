"""Main Agent-MoE execution engine."""

from __future__ import annotations

from hashlib import sha256
import random
from typing import Callable

import numpy as np
import torch

from agent_moe.core.embedder import StateEmbedder
from agent_moe.core.fuser import LLMFuser
from agent_moe.core.router import NoisyTopKRouter
from agent_moe.core.types import (
    AgentState,
    CounterfactualExpertResult,
    EngineConfig,
    EngineRunResult,
    EvaluationSample,
    ExpertOutput,
    MemoryView,
    StepRecord,
)
from agent_moe.experts.base import BaseExpert, build_expert_pool
from agent_moe.memory.base import BaseMemory
from agent_moe.memory.episodic import EpisodicMemory
from agent_moe.tools.llm_client import UnifiedLLMClient
from agent_moe.tools.sandbox import PythonSandbox
from agent_moe.tools.search import WebSearchTool


class AgentMoEEngine:
    """Multi-step engine that orchestrates memory, routing, experts, and fusion."""

    def __init__(
        self,
        config: EngineConfig,
        memory: BaseMemory | None = None,
        llm_client: UnifiedLLMClient | None = None,
        search_tool: WebSearchTool | None = None,
        sandbox: PythonSandbox | None = None,
        experts: dict[str, BaseExpert] | None = None,
        embedder: StateEmbedder | None = None,
        router: NoisyTopKRouter | None = None,
        fuser: LLMFuser | None = None,
    ) -> None:
        self.config = config
        self._set_seed(config.seed)
        self.llm_client = llm_client or UnifiedLLMClient(config.llm)
        self.search_tool = search_tool or WebSearchTool(config.search)
        self.sandbox = sandbox or PythonSandbox(config.sandbox)
        self.memory = memory or EpisodicMemory(config.memory)
        self.embedder = embedder or StateEmbedder(config.embedder)
        self.config.router.embedding_dim = self.embedder.embedding_dim
        self.experts = experts or build_expert_pool(
            config=config.experts,
            llm_client=self.llm_client,
            search_tool=self.search_tool,
            sandbox=self.sandbox,
        )
        self.expert_names = list(self.experts.keys())
        self.router = router or NoisyTopKRouter(self.expert_names, config.router)
        self.fuser = fuser or LLMFuser(self.llm_client)

    def run(
        self,
        query: str,
        task_id: str | None = None,
        dataset_name: str = "interactive",
        gold_answer: str | None = None,
        context: str = "",
    ) -> EngineRunResult:
        """Run the full multi-step loop for a single query."""

        resolved_task_id = task_id or self._task_id_for_query(query)
        self.memory.reset(resolved_task_id)
        composed_query = self._compose_query(query=query, context=context)
        state = AgentState(
            query=composed_query,
            scratchpad="",
            trajectory=[],
            meta={
                "task_id": resolved_task_id,
                "dataset_name": dataset_name,
                "gold_answer": gold_answer,
            },
        )

        total_cost_proxy = 0.0
        final_output = ExpertOutput(
            expert_name="engine",
            final_answer="",
            scratchpad=None,
            observations=[],
            metadata={},
            error="No steps executed.",
        )

        for step_index in range(self.config.max_steps):
            memory_view = self.memory.retrieve(state, k=self.config.memory.mem_topk)
            state.memory = memory_view
            embedding = self.embedder.embed(state)
            if embedding.shape[0] != self.router.config.embedding_dim:
                raise ValueError(
                    "Embedder dimension does not match router dimension. "
                    f"Expected {self.router.config.embedding_dim}, received {embedding.shape[0]}."
                )
            route_decision = self.router(embedding)
            expert_outputs = self._run_experts(state, route_decision.topk_expert_names)
            chosen_output = (
                expert_outputs[0]
                if len(expert_outputs) == 1
                else self.fuser.fuse(state, expert_outputs, route_decision)
            )
            reward = self._maybe_compute_reward(
                dataset_name=dataset_name,
                gold_answer=gold_answer,
                expert_output=chosen_output,
            )

            step_record = StepRecord(
                step_index=step_index,
                memory_view=memory_view,
                route_decision=route_decision,
                expert_outputs=expert_outputs,
                chosen_output=chosen_output,
                reward=reward,
                metadata={
                    "retrieved_ids": memory_view.retrieved_ids,
                    "memory_total_chars": memory_view.total_chars,
                    "memory_budget_chars": memory_view.budget_chars,
                },
            )
            new_items = self.memory.post_step_update(
                state=state,
                step=step_record,
                expert_output=chosen_output,
                reward=reward,
            )
            self.memory.write(new_items)
            self.memory.compress_if_needed()
            post_write_view = self.memory.retrieve(state, k=self.config.memory.mem_topk)
            state.memory = post_write_view
            step_record.metadata.update(
                {
                    "post_write_memory_chars": post_write_view.total_chars,
                    "compression_applied": post_write_view.compression_applied,
                    "memory_buffer_size": post_write_view.metadata.get("buffer_size", 0),
                    "written_memory_ids": [item.item_id for item in new_items],
                }
            )
            state.trajectory.append(step_record)
            state.scratchpad = self._next_scratchpad(state.scratchpad, chosen_output)
            total_cost_proxy += self._cost_proxy(chosen_output)
            final_output = chosen_output
            step_record.done = self._should_stop(chosen_output)
            if step_record.done:
                break

        return EngineRunResult(
            task_id=resolved_task_id,
            final_output=final_output,
            final_state=state,
            total_cost_proxy=total_cost_proxy,
            terminated_at_step=len(state.trajectory),
            metadata={"expert_names": self.expert_names},
        )

    def run_sample(self, sample: EvaluationSample) -> EngineRunResult:
        """Run the engine for a typed benchmark sample."""

        return self.run(
            query=sample.query,
            task_id=sample.sample_id,
            dataset_name=sample.dataset_name,
            gold_answer=sample.answer,
            context=sample.context,
        )

    def collect_counterfactuals(
        self,
        sample: EvaluationSample,
        metric_fn: Callable[[str, str], float],
    ) -> list[CounterfactualExpertResult]:
        """Run all experts offline and score them against the benchmark answer."""

        state = AgentState(
            query=self._compose_query(query=sample.query, context=sample.context),
            memory=MemoryView(),
            meta={"task_id": sample.sample_id, "dataset_name": sample.dataset_name},
        )
        results: list[CounterfactualExpertResult] = []
        expert_names = self.expert_names[: self.config.training.max_offline_experts] or self.expert_names
        for expert_name in expert_names:
            output = self.experts[expert_name].generate(state)
            correctness = metric_fn(output.final_answer, sample.answer)
            reward = self.compute_reward(correctness, output)
            results.append(
                CounterfactualExpertResult(
                    expert_name=expert_name,
                    output=output,
                    correctness_metric=correctness,
                    reward=reward,
                    metadata={"sample_id": sample.sample_id},
                )
            )
        return results

    def compute_reward(self, correctness_metric: float, expert_output: ExpertOutput) -> float:
        """Compute the V0 metric-only reward with cost and verbosity heuristics."""

        cost = self._cost_proxy(expert_output)
        verbosity = len(expert_output.final_answer.strip()) / 100.0
        early_exit_bonus = (
            self.config.training.early_exit_bonus if expert_output.expert_name == "early_exit" else 0.0
        )
        return (
            correctness_metric
            - (self.config.training.lambda_cost * cost)
            - (self.config.training.mu_verbosity * verbosity)
            + early_exit_bonus
        )

    def _run_experts(self, state: AgentState, expert_names: list[str]) -> list[ExpertOutput]:
        outputs: list[ExpertOutput] = []
        for expert_name in expert_names:
            output = self.experts[expert_name].generate(state)
            outputs.append(output)
        return outputs

    def _maybe_compute_reward(
        self,
        dataset_name: str,
        gold_answer: str | None,
        expert_output: ExpertOutput,
    ) -> float | None:
        if gold_answer is None:
            return None
        metric_fn = self._metric_fn(dataset_name)
        correctness = metric_fn(expert_output.final_answer, gold_answer)
        return self.compute_reward(correctness, expert_output)

    def _metric_fn(self, dataset_name: str) -> Callable[[str, str], float]:
        normalized = dataset_name.lower()
        if normalized == "gsm8k":
            from agent_moe.eval.metrics.gsm8k import gsm8k_accuracy

            return gsm8k_accuracy
        if normalized == "hotpotqa":
            from agent_moe.eval.metrics.hotpotqa import hotpotqa_exact_match

            return hotpotqa_exact_match
        return lambda prediction, answer: float(prediction.strip().lower() == answer.strip().lower())

    def _cost_proxy(self, expert_output: ExpertOutput) -> float:
        tokens = float(expert_output.metadata.get("tokens", 0))
        estimated_cost = float(expert_output.metadata.get("estimated_cost", 0.0))
        tool_cost = 0.1 * len(expert_output.tool_calls)
        return estimated_cost + (tokens / 1000.0) + tool_cost

    def _next_scratchpad(self, current: str, output: ExpertOutput) -> str:
        parts = [part for part in [current.strip(), output.scratchpad or output.final_answer] if part]
        combined = "\n".join(parts)
        return combined[-1200:]

    def _should_stop(self, expert_output: ExpertOutput) -> bool:
        if not self.config.stop_on_final:
            return False
        return bool(expert_output.final_answer.strip()) and expert_output.error is None

    def _compose_query(self, query: str, context: str) -> str:
        if not context.strip():
            return query
        return f"{query}\n\nContext:\n{context.strip()}"

    def _task_id_for_query(self, query: str) -> str:
        digest = sha256(query.encode("utf-8")).hexdigest()[:12]
        return f"task-{digest}"

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
