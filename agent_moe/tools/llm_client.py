"""Unified, model-agnostic LLM wrapper with a deterministic fallback."""

from __future__ import annotations

import os
import time
from typing import Any

from agent_moe.core.types import LLMConfig, LLMMessage, LLMResponse


class UnifiedLLMClient:
    """Minimal wrapper around provider-specific LLM APIs."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def is_available(self) -> bool:
        """Return whether an external provider is configured."""

        if self.config.provider != "openai":
            return False
        return bool(os.getenv(self.config.api_key_env))

    def generate(self, messages: list[LLMMessage]) -> LLMResponse:
        """Generate text from a list of structured messages."""

        if self.is_available():
            try:
                return self._generate_openai(messages)
            except Exception as exc:  # pragma: no cover - external API path
                if not self.config.allow_mock_fallback:
                    raise
                return self._mock_response(messages, error=str(exc))
        return self._mock_response(messages, error=None)

    def generate_text(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Convenience wrapper for the common system+user prompting pattern."""

        return self.generate(
            [
                LLMMessage(role="system", content=system_prompt),
                LLMMessage(role="user", content=user_prompt),
            ]
        )

    def _generate_openai(self, messages: list[LLMMessage]) -> LLMResponse:
        """Call the OpenAI chat completions endpoint when configured."""

        from openai import OpenAI  # type: ignore

        client = OpenAI(
            api_key=os.getenv(self.config.api_key_env),
            base_url=self.config.api_base,
        )
        started_at = time.perf_counter()
        completion = client.chat.completions.create(
            model=self.config.model_name,
            messages=[{"role": message.role, "content": message.content} for message in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            timeout=self.config.timeout_seconds,
        )
        latency = time.perf_counter() - started_at
        text = completion.choices[0].message.content or ""
        usage = getattr(completion, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return LLMResponse(
            text=text.strip(),
            model_name=self.config.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_seconds=latency,
            estimated_cost=self._estimate_cost(prompt_tokens + completion_tokens),
            metadata={"provider": self.config.provider},
        )

    def _mock_response(self, messages: list[LLMMessage], error: str | None) -> LLMResponse:
        """Return a deterministic fallback response when no API is configured."""

        started_at = time.perf_counter()
        user_messages = [message.content.strip() for message in messages if message.role == "user"]
        text = user_messages[-1] if user_messages else messages[-1].content.strip()
        text = self._mock_complete(text)
        latency = time.perf_counter() - started_at
        total_tokens = self._estimate_tokens(" ".join(message.content for message in messages))
        completion_tokens = self._estimate_tokens(text)
        metadata: dict[str, Any] = {"provider": "mock", "fallback": True}
        if error:
            metadata["fallback_error"] = error
        return LLMResponse(
            text=text,
            model_name=f"{self.config.model_name}-mock",
            prompt_tokens=total_tokens,
            completion_tokens=completion_tokens,
            latency_seconds=latency,
            estimated_cost=0.0,
            metadata=metadata,
        )

    def _mock_complete(self, prompt: str) -> str:
        """Heuristic completion used when the external provider is unavailable."""

        lowered = prompt.lower()
        if "synthesize" in lowered or "best final answer" in lowered:
            marker = "expert answer:"
            for line in prompt.splitlines():
                if marker in line.lower():
                    return line.split(":", 1)[-1].strip()
        if "final answer" in lowered:
            lines = [line.strip() for line in prompt.splitlines() if line.strip()]
            return lines[-1][: self.config.max_tokens * 4]
        return prompt[: min(len(prompt), 300)]

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def _estimate_cost(self, total_tokens: int) -> float:
        return float(total_tokens) * 1e-6
