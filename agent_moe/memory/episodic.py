"""Plan A episodic memory implementation."""

from __future__ import annotations

from collections import deque
from hashlib import sha256
import re
import time

from agent_moe.core.types import AgentState, ExpertOutput, MemoryConfig, MemoryItem, MemoryView, StepRecord
from agent_moe.memory.base import BaseMemory
from agent_moe.memory.compressor import MemoryCompressor


class EpisodicMemory(BaseMemory):
    """Layered and bounded memory with retrieval, compression, and logging."""

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self._buffer: deque[MemoryItem] = deque(maxlen=config.episodic_capacity)
        self._summary: str = ""
        self._task_id: str | None = None
        self._compression_applied_last: bool = False
        self._step_counter: int = 0
        self._compressor = MemoryCompressor()

    def reset(self, task_id: str) -> None:
        """Reset memory for a new episode."""

        if self._task_id == task_id and not self.config.reset_each_task:
            return
        self._task_id = task_id
        self._buffer.clear()
        self._summary = ""
        self._compression_applied_last = False
        self._step_counter = 0

    def retrieve(self, state: AgentState, k: int) -> MemoryView:
        """Retrieve a bounded memory view based on lexical overlap and recency."""

        now = time.time()
        query_terms = self._tokenize(f"{state.query} {state.scratchpad}")
        live_items = [item for item in self._buffer if not self._is_expired(item, now)]

        scored = sorted(
            live_items,
            key=lambda item: self._score_item(item, query_terms, now),
            reverse=True,
        )

        remaining_chars = self.config.total_char_budget
        summary = self._summary[: self.config.summary_char_budget]
        remaining_chars -= len(summary)
        selected: list[MemoryItem] = []

        for item in scored[: max(k, self.config.mem_topk)]:
            content = item.content[: self.config.item_char_budget]
            if len(content) > remaining_chars:
                continue
            item.last_accessed_at = now
            selected.append(
                MemoryItem(
                    item_id=item.item_id,
                    content=content,
                    source=item.source,
                    importance=item.importance,
                    created_at=item.created_at,
                    last_accessed_at=item.last_accessed_at,
                    ttl_seconds=item.ttl_seconds,
                    metadata=dict(item.metadata),
                )
            )
            remaining_chars -= len(content)
            if len(selected) >= k:
                break

        total_chars = len(summary) + sum(len(item.content) for item in selected)
        return MemoryView(
            items=selected,
            summary=summary,
            retrieved_ids=[item.item_id for item in selected],
            total_available=len(live_items),
            total_chars=total_chars,
            budget_chars=self.config.total_char_budget,
            compression_applied=self._compression_applied_last,
            metadata={
                "remaining_chars": remaining_chars,
                "buffer_size": len(self._buffer),
                "summary_chars": len(summary),
            },
        )

    def write(self, items: list[MemoryItem]) -> None:
        """Append memory items with optional deduplication."""

        existing_keys = {self._dedup_key(item.content) for item in self._buffer}
        for item in items:
            content = item.content.strip()[: self.config.item_char_budget]
            if not content:
                continue
            if self.config.dedup and self._dedup_key(content) in existing_keys:
                continue
            normalized = MemoryItem(
                item_id=item.item_id,
                content=content,
                source=item.source,
                importance=max(0.0, min(1.0, item.importance)),
                created_at=item.created_at,
                last_accessed_at=item.last_accessed_at,
                ttl_seconds=item.ttl_seconds or self.config.ttl_seconds,
                metadata=dict(item.metadata),
            )
            self._buffer.append(normalized)
            existing_keys.add(self._dedup_key(content))

    def post_step_update(
        self,
        state: AgentState,
        step: StepRecord,
        expert_output: ExpertOutput,
        reward: float | None,
    ) -> list[MemoryItem]:
        """Create memory entries from the latest expert output and observations."""

        self._step_counter += 1
        items: list[MemoryItem] = []
        base_importance = 0.5 if reward is None else max(0.0, min(1.0, 0.5 + reward / 2.0))
        if expert_output.final_answer.strip():
            items.append(
                MemoryItem(
                    item_id=self._build_item_id(f"answer-{step.step_index}"),
                    content=f"Q: {state.query}\nA: {expert_output.final_answer.strip()}",
                    source=f"step_{step.step_index}_answer",
                    importance=base_importance,
                    metadata={"expert_name": expert_output.expert_name, "reward": reward},
                )
            )
        if expert_output.scratchpad:
            items.append(
                MemoryItem(
                    item_id=self._build_item_id(f"scratchpad-{step.step_index}"),
                    content=expert_output.scratchpad.strip(),
                    source=f"step_{step.step_index}_scratchpad",
                    importance=max(base_importance - 0.1, 0.0),
                    metadata={"expert_name": expert_output.expert_name},
                )
            )
        for observation_index, observation in enumerate(expert_output.observations):
            items.append(
                MemoryItem(
                    item_id=self._build_item_id(f"obs-{step.step_index}-{observation_index}"),
                    content=observation.strip(),
                    source=f"step_{step.step_index}_observation",
                    importance=max(base_importance - 0.15, 0.0),
                    metadata={"expert_name": expert_output.expert_name},
                )
            )
        return items

    def compress_if_needed(self) -> None:
        """Compress memory into a bounded summary when budgets are exceeded."""

        total_chars = sum(len(item.content) for item in self._buffer)
        should_compress = total_chars >= self.config.compression_trigger_chars or (
            self._step_counter > 0 and self._step_counter % self.config.compression_interval == 0
        )
        if not should_compress:
            self._compression_applied_last = False
            return

        items = list(self._buffer)
        if not items:
            self._compression_applied_last = False
            return

        split_index = max(1, len(items) // 2)
        older_items = items[:split_index]
        retained_items = items[split_index:]
        self._summary = self._compressor.compress(
            older_items,
            existing_summary=self._summary,
            max_chars=self.config.summary_char_budget,
        )
        self._buffer = deque(retained_items, maxlen=self.config.episodic_capacity)
        self._compression_applied_last = True

    def _is_expired(self, item: MemoryItem, now: float) -> bool:
        if item.ttl_seconds is None:
            return False
        return now > item.created_at + item.ttl_seconds

    def _score_item(self, item: MemoryItem, query_terms: set[str], now: float) -> float:
        content_terms = self._tokenize(item.content)
        overlap = len(query_terms & content_terms) / max(len(query_terms) or 1, 1)
        recency = 1.0 / max(now - item.last_accessed_at + 1.0, 1.0)
        return (0.6 * item.importance) + (0.3 * overlap) + (0.1 * recency)

    def _dedup_key(self, content: str) -> str:
        return sha256(content.strip().lower().encode("utf-8")).hexdigest()

    def _build_item_id(self, suffix: str) -> str:
        prefix = self._task_id or "task"
        return f"{prefix}-{suffix}-{self._step_counter}"

    def _tokenize(self, text: str) -> set[str]:
        return {token for token in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(token) > 1}
