"""Async evaluation runner for supported benchmarks."""

from __future__ import annotations

import asyncio
from typing import Callable
from dataclasses import asdict
import json
from pathlib import Path

from agent_moe.core.engine import AgentMoEEngine
from agent_moe.core.types import EngineRunResult, EvalConfig, EvaluationRecord, EvaluationSample
from agent_moe.eval.metrics.gsm8k import gsm8k_accuracy
from agent_moe.eval.metrics.hotpotqa import hotpotqa_exact_match


class EvaluationRunner:
    """Load benchmark samples, run inference, and cache per-sample results."""

    def __init__(self, engine: AgentMoEEngine, config: EvalConfig) -> None:
        self.engine = engine
        self.config = config
        self.cache_path = Path(config.cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache = self._load_cache()
        self._cache_lock = asyncio.Lock()

    async def evaluate(self, dataset_names: list[str] | None = None) -> list[EvaluationRecord]:
        """Evaluate one or more configured datasets with bounded concurrency."""

        records: list[EvaluationRecord] = []
        for dataset_name in dataset_names or self.config.datasets:
            samples = self.load_samples(dataset_name=dataset_name, split=self.config.split, limit=self.config.limit)
            semaphore = asyncio.Semaphore(self.config.concurrency)
            tasks = [self._evaluate_sample(sample, semaphore) for sample in samples]
            dataset_records = await asyncio.gather(*tasks)
            records.extend(dataset_records)
        return records

    def load_samples(self, dataset_name: str, split: str, limit: int) -> list[EvaluationSample]:
        """Load typed evaluation samples from Hugging Face datasets."""

        from datasets import load_dataset  # type: ignore

        if dataset_name.lower() == "gsm8k":
            dataset = load_dataset("openai/gsm8k", "main", split=split)
            return [
                EvaluationSample(
                    sample_id=f"gsm8k-{index}",
                    dataset_name="gsm8k",
                    query=record["question"],
                    answer=record["answer"],
                )
                for index, record in enumerate(dataset.select(range(min(limit, len(dataset)))))
            ]
        if dataset_name.lower() == "hotpotqa":
            dataset = load_dataset("hotpot_qa", "fullwiki", split=split)
            samples: list[EvaluationSample] = []
            for index, record in enumerate(dataset.select(range(min(limit, len(dataset))))):
                context = self._serialize_hotpot_context(record.get("context", {}))
                samples.append(
                    EvaluationSample(
                        sample_id=f"hotpotqa-{index}",
                        dataset_name="hotpotqa",
                        query=record["question"],
                        answer=record["answer"],
                        context=context,
                    )
                )
            return samples
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    async def _evaluate_sample(
        self,
        sample: EvaluationSample,
        semaphore: asyncio.Semaphore,
    ) -> EvaluationRecord:
        cached = self._cache.get(sample.sample_id)
        if cached is not None:
            return self._record_from_dict(cached)

        async with semaphore:
            run_result = await asyncio.to_thread(self.engine.run_sample, sample)
            record = self._build_record(sample, run_result)
            async with self._cache_lock:
                self._append_cache(record)
                self._cache[sample.sample_id] = asdict(record)
            return record

    def _build_record(self, sample: EvaluationSample, run_result: EngineRunResult) -> EvaluationRecord:
        metric_name, metric_fn = self._metric_for_dataset(sample.dataset_name)
        metric_value = metric_fn(run_result.final_output.final_answer, sample.answer)
        last_step = run_result.final_state.trajectory[-1] if run_result.final_state.trajectory else None
        chosen_experts = last_step.route_decision.topk_expert_names if last_step and last_step.route_decision else []
        route_probs = last_step.route_decision.topk_probs if last_step and last_step.route_decision else []
        memory_stats = {
            "trajectory_steps": len(run_result.final_state.trajectory),
            "final_memory_chars": run_result.final_state.memory.total_chars,
            "final_memory_items": len(run_result.final_state.memory.items),
        }
        if last_step is not None:
            memory_stats.update(last_step.metadata)

        return EvaluationRecord(
            sample=sample,
            final_answer=run_result.final_output.final_answer,
            metric_name=metric_name,
            metric_value=metric_value,
            chosen_experts=chosen_experts,
            route_probs=route_probs,
            cost_proxy=run_result.total_cost_proxy,
            memory_stats=memory_stats,
            metadata={
                "task_id": run_result.task_id,
                "expert_name": run_result.final_output.expert_name,
            },
        )

    def _metric_for_dataset(self, dataset_name: str) -> tuple[str, Callable[[str, str], float]]:
        if dataset_name.lower() == "gsm8k":
            return "gsm8k_accuracy", gsm8k_accuracy
        if dataset_name.lower() == "hotpotqa":
            return "hotpotqa_exact_match", hotpotqa_exact_match
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    def _serialize_hotpot_context(self, context: dict) -> str:
        titles = context.get("title", [])
        sentences = context.get("sentences", [])
        parts: list[str] = []
        for title, sentence_list in zip(titles[:3], sentences[:3]):
            joined = " ".join(sentence_list[:3])
            parts.append(f"{title}: {joined}")
        return "\n".join(parts)

    def _load_cache(self) -> dict[str, dict]:
        if not self.cache_path.exists():
            return {}
        cache: dict[str, dict] = {}
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            cache[payload["sample"]["sample_id"]] = payload
        return cache

    def _append_cache(self, record: EvaluationRecord) -> None:
        with self.cache_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")

    def _record_from_dict(self, payload: dict) -> EvaluationRecord:
        sample = EvaluationSample(**payload["sample"])
        return EvaluationRecord(
            sample=sample,
            final_answer=payload["final_answer"],
            metric_name=payload["metric_name"],
            metric_value=payload["metric_value"],
            chosen_experts=payload["chosen_experts"],
            route_probs=payload["route_probs"],
            cost_proxy=payload["cost_proxy"],
            memory_stats=payload["memory_stats"],
            metadata=payload.get("metadata", {}),
        )
