"""Command-line interface for Agent-MoE."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import fields, is_dataclass
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from agent_moe.core.engine import AgentMoEEngine
from agent_moe.core.types import EngineConfig, EvaluationRecord, EvaluationSample
from agent_moe.eval.runner import EvaluationRunner
from agent_moe.train.offline_supervised import OfflineSupervisedRouterTrainer
from agent_moe.train.reinforce import ReinforceTrainer


def load_config(path: str | None) -> EngineConfig:
    """Load a YAML config into the nested EngineConfig dataclasses."""

    config = EngineConfig()
    if path is None:
        return config
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    _merge_dataclass(config, payload)
    return config


def main() -> None:
    """Entry point for the Agent-MoE CLI."""

    parser = argparse.ArgumentParser(description="Agent-MoE CLI")
    parser.add_argument("--config", type=str, default="agent_moe/configs/default.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the agent on a single query.")
    run_parser.add_argument("--query", type=str, required=True)

    eval_parser = subparsers.add_parser("eval", help="Evaluate the agent on configured benchmarks.")
    eval_parser.add_argument("--datasets", nargs="*", default=None)
    eval_parser.add_argument("--limit", type=int, default=None)

    train_parser = subparsers.add_parser("train-offline", help="Train the router with offline supervision.")
    train_parser.add_argument("--datasets", nargs="*", default=None)
    train_parser.add_argument("--limit", type=int, default=None)
    train_parser.add_argument("--algorithm", choices=["offline_supervised", "reinforce"], default=None)
    train_parser.add_argument("--save-router", type=str, default=None)

    args = parser.parse_args()
    config = load_config(args.config)
    engine = AgentMoEEngine(config=config)

    if args.command == "run":
        result = engine.run(query=args.query)
        print(result.final_output.final_answer)
        print(
            json.dumps(
                {
                    "task_id": result.task_id,
                    "expert": result.final_output.expert_name,
                    "cost_proxy": result.total_cost_proxy,
                    "steps": result.terminated_at_step,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if args.command == "eval":
        if args.datasets:
            config.eval.datasets = args.datasets
        if args.limit is not None:
            config.eval.limit = args.limit
        records = asyncio.run(EvaluationRunner(engine=engine, config=config.eval).evaluate())
        print(_summarize_eval(records))
        return

    if args.datasets:
        config.eval.datasets = args.datasets
    if args.limit is not None:
        config.eval.limit = args.limit
    runner = EvaluationRunner(engine=engine, config=config.eval)
    samples = _collect_samples(runner, config.eval.datasets, config.eval.limit)
    algorithm = args.algorithm or config.training.algorithm
    if algorithm == "offline_supervised":
        metrics = OfflineSupervisedRouterTrainer(engine).fit(samples)
    else:
        metrics = ReinforceTrainer(engine).fit(samples)
    if args.save_router:
        torch.save(engine.router.state_dict(), args.save_router)
    print(json.dumps(metrics, indent=2, sort_keys=True))


def _collect_samples(
    runner: EvaluationRunner,
    dataset_names: list[str],
    limit: int,
) -> list[EvaluationSample]:
    samples: list[EvaluationSample] = []
    for dataset_name in dataset_names:
        samples.extend(runner.load_samples(dataset_name=dataset_name, split=runner.config.split, limit=limit))
    return samples


def _summarize_eval(records: list[EvaluationRecord]) -> str:
    if not records:
        return json.dumps({"records": 0}, indent=2, sort_keys=True)
    by_dataset: dict[str, list[float]] = {}
    for record in records:
        by_dataset.setdefault(record.sample.dataset_name, []).append(record.metric_value)
    payload = {
        dataset: {
            "count": len(values),
            "average_metric": sum(values) / max(len(values), 1),
        }
        for dataset, values in sorted(by_dataset.items())
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def _merge_dataclass(instance: Any, payload: dict[str, Any]) -> None:
    for field_info in fields(instance):
        if field_info.name not in payload:
            continue
        current_value = getattr(instance, field_info.name)
        new_value = payload[field_info.name]
        if is_dataclass(current_value) and isinstance(new_value, dict):
            _merge_dataclass(current_value, new_value)
        else:
            setattr(instance, field_info.name, new_value)


if __name__ == "__main__":
    main()
