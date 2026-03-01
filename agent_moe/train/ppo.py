"""PPO interface stub for future online policy optimization."""

from __future__ import annotations

from agent_moe.core.engine import AgentMoEEngine
from agent_moe.core.types import EvaluationSample


class PPOTrainerStub:
    """Placeholder class for a future PPO implementation."""

    def __init__(self, engine: AgentMoEEngine) -> None:
        self.engine = engine

    def fit(self, samples: list[EvaluationSample]) -> dict[str, float]:
        """Return a stub result until PPO is implemented."""

        return {
            "samples": float(len(samples)),
            "implemented": 0.0,
        }
