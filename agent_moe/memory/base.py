"""Base interfaces for Plan A memory."""

from __future__ import annotations

from abc import ABC, abstractmethod

from agent_moe.core.types import AgentState, ExpertOutput, MemoryItem, MemoryView, StepRecord


class BaseMemory(ABC):
    """Abstract interface for the non-routed memory subsystem."""

    @abstractmethod
    def retrieve(self, state: AgentState, k: int) -> MemoryView:
        """Return a bounded memory view for the current state."""

    @abstractmethod
    def write(self, items: list[MemoryItem]) -> None:
        """Persist new memory items."""

    @abstractmethod
    def post_step_update(
        self,
        state: AgentState,
        step: StepRecord,
        expert_output: ExpertOutput,
        reward: float | None,
    ) -> list[MemoryItem]:
        """Generate memory items from the latest step."""

    @abstractmethod
    def compress_if_needed(self) -> None:
        """Compress memory state when the configured budget is exceeded."""

    @abstractmethod
    def reset(self, task_id: str) -> None:
        """Reset memory for a new benchmark episode."""
