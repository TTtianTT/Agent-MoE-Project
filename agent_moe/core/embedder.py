"""State embedding utilities for Agent-MoE."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

import numpy as np
import torch

from agent_moe.core.types import AgentState, EmbedderConfig
from agent_moe.memory.cache import EmbeddingCache


class StateEmbedder:
    """Canonical state serializer and embedding backend wrapper."""

    def __init__(self, config: EmbedderConfig) -> None:
        self.config = config
        self.cache = EmbeddingCache(config.cache_dir)
        self._model: Any | None = None
        self.embedding_dim = config.fallback_hash_dim

    def state_to_text(self, state: AgentState) -> str:
        """Serialize state deterministically under a fixed character budget."""

        sections: list[str] = []
        remaining = self.config.max_state_chars

        def append_section(tag: str, body: str) -> None:
            nonlocal remaining
            text = body.strip()
            if not text or remaining <= 0:
                return
            section = f"[{tag}]\n{text}\n"
            if len(section) > remaining:
                header = f"[{tag}]\n"
                available = max(0, remaining - len(header) - 1)
                if available <= 0:
                    return
                trimmed = text[: max(0, available - 3)].rstrip()
                text = f"{trimmed}..." if trimmed else ""
                section = f"{header}{text}\n"
            sections.append(section)
            remaining -= len(section)

        append_section("QUERY", state.query)
        append_section("SCRATCHPAD", state.scratchpad)
        append_section("MEMORY_SUMMARY", state.memory.summary)

        memory_lines: list[str] = []
        for item in state.memory.items[: self.config.max_memory_items]:
            memory_lines.append(
                f"{item.item_id}|{item.source}|importance={item.importance:.3f}|content={item.content}"
            )
        append_section("MEMORY_ITEMS", "\n".join(memory_lines))

        trajectory_lines: list[str] = []
        for step in state.trajectory[-self.config.max_trajectory_steps :]:
            experts = ",".join(step.route_decision.topk_expert_names) if step.route_decision else ""
            answer = step.chosen_output.final_answer if step.chosen_output is not None else ""
            trajectory_lines.append(
                f"step={step.step_index}|experts={experts}|reward={step.reward}|answer={answer}"
            )
        append_section("TRAJECTORY", "\n".join(trajectory_lines))

        if state.meta:
            append_section(
                "META",
                json.dumps(state.meta, sort_keys=True, default=str, ensure_ascii=True),
            )

        return "".join(sections).strip()

    def embed(self, state: AgentState) -> torch.Tensor:
        """Embed the canonical state text with caching."""

        state_text = self.state_to_text(state)
        cache_key = self.text_hash(state_text)
        cached = self.cache.get(cache_key)
        if cached is not None:
            self.embedding_dim = int(cached.shape[0])
            return cached

        vector = self._embed_text(state_text)
        self.cache.set(cache_key, vector)
        self.embedding_dim = int(vector.shape[0])
        return vector

    def text_hash(self, text: str) -> str:
        """Return a stable content hash for the serialized state."""

        return sha256(text.encode("utf-8")).hexdigest()

    def _embed_text(self, text: str) -> torch.Tensor:
        backend = self.config.backend.lower()
        if backend == "sentence-transformers":
            try:
                return self._sentence_transformer_embed(text)
            except Exception:
                return self._hash_embed(text)
        if backend == "api":
            try:
                return self._api_embed(text)
            except Exception:
                return self._hash_embed(text)
        return self._hash_embed(text)

    def _sentence_transformer_embed(self, text: str) -> torch.Tensor:
        from sentence_transformers import SentenceTransformer  # type: ignore

        if self._model is None:
            self._model = SentenceTransformer(self.config.model_name, device=self.config.device)
        vector = self._model.encode(text, show_progress_bar=False, normalize_embeddings=True)
        tensor = torch.tensor(vector, dtype=torch.float32)
        return tensor

    def _api_embed(self, text: str) -> torch.Tensor:
        from openai import OpenAI  # type: ignore
        import os

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.embeddings.create(model=self.config.model_name, input=text)
        vector = response.data[0].embedding
        return torch.tensor(vector, dtype=torch.float32)

    def _hash_embed(self, text: str) -> torch.Tensor:
        digest = sha256(text.encode("utf-8")).digest()
        raw = np.frombuffer(digest * ((self.config.fallback_hash_dim // len(digest)) + 1), dtype=np.uint8)
        raw = raw[: self.config.fallback_hash_dim].astype(np.float32)
        vector = (raw / 127.5) - 1.0
        norm = float(np.linalg.norm(vector)) or 1.0
        return torch.tensor(vector / norm, dtype=torch.float32)
