"""Offline counterfactual supervised routing trainer."""

from __future__ import annotations

from statistics import mean

import torch
import torch.nn.functional as F

from agent_moe.core.types import AgentState, EvaluationSample
from agent_moe.core.engine import AgentMoEEngine
from agent_moe.core.types import MemoryView


class OfflineSupervisedRouterTrainer:
    """Train the router with benchmark-derived counterfactual labels."""

    def __init__(self, engine: AgentMoEEngine) -> None:
        self.engine = engine

    def fit(self, samples: list[EvaluationSample]) -> dict[str, float]:
        """Fit the router using offline expert rollouts."""

        if not samples:
            return {"loss": 0.0}

        optimizer = torch.optim.Adam(
            self.engine.router.parameters(),
            lr=self.engine.config.training.learning_rate,
            weight_decay=self.engine.config.training.weight_decay,
        )
        losses: list[float] = []
        self.engine.router.train()

        for _ in range(self.engine.config.training.epochs):
            for batch in self._batched(samples, self.engine.config.training.batch_size):
                optimizer.zero_grad()
                batch_loss = torch.tensor(0.0, dtype=torch.float32)
                for sample in batch:
                    metric_fn = self.engine._metric_fn(sample.dataset_name)
                    counterfactuals = self.engine.collect_counterfactuals(sample, metric_fn)
                    reward_by_expert = {result.expert_name: result.reward for result in counterfactuals}

                    state = AgentState(
                        query=self.engine._compose_query(query=sample.query, context=sample.context),
                        scratchpad="",
                        trajectory=[],
                        memory=MemoryView(),
                        meta={"task_id": sample.sample_id, "dataset_name": sample.dataset_name},
                    )
                    embedding = self.engine.embedder.embed(state)
                    logits, probs = self.engine.router.forward_batch(embedding.unsqueeze(0))
                    target = self._target_distribution(reward_by_expert)
                    log_probs = F.log_softmax(logits.squeeze(0), dim=-1)
                    loss = -(target * log_probs).sum() + self.engine.router.compute_aux_loss(probs)
                    batch_loss = batch_loss + loss

                batch_loss = batch_loss / max(len(batch), 1)
                batch_loss.backward()
                optimizer.step()
                losses.append(float(batch_loss.item()))

        self.engine.router.eval()
        return {"loss": mean(losses) if losses else 0.0}

    def _target_distribution(self, reward_by_expert: dict[str, float]) -> torch.Tensor:
        target = torch.zeros(len(self.engine.expert_names), dtype=torch.float32)
        rewards = torch.tensor(
            [reward_by_expert.get(expert_name, -1e9) for expert_name in self.engine.expert_names],
            dtype=torch.float32,
        )
        if self.engine.config.training.use_soft_labels and len(self.engine.expert_names) > 1:
            top_count = min(2, len(self.engine.expert_names))
            top_values, top_indices = torch.topk(rewards, k=top_count)
            weights = F.softmax(top_values, dim=0)
            target[top_indices] = weights
            return target
        best_index = int(torch.argmax(rewards).item())
        target[best_index] = 1.0
        return target

    def _batched(self, items: list[EvaluationSample], batch_size: int) -> list[list[EvaluationSample]]:
        return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]
