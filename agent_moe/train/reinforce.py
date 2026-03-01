"""REINFORCE training stub for future online optimization."""

from __future__ import annotations

from agent_moe.core.engine import AgentMoEEngine
from agent_moe.core.types import EvaluationSample


class ReinforceTrainer:
    """Placeholder trainer for future policy-gradient work."""

    def __init__(self, engine: AgentMoEEngine) -> None:
        self.engine = engine

    def fit(self, samples: list[EvaluationSample]) -> dict[str, float]:
        """Return a stub result until REINFORCE is implemented."""

        return {
            "samples": float(len(samples)),
            "status": 0.0,
        }
