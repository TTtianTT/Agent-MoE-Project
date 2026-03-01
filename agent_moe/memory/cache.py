"""File-backed caches used by embedding and tool subsystems."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch


T = TypeVar("T")


class JsonCache:
    """Simple JSON-per-key cache with deterministic file names."""

    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def set(self, key: str, value: dict[str, Any] | T) -> None:
        path = self._path(key)
        payload = asdict(value) if is_dataclass(value) else value
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


class EmbeddingCache:
    """Numpy-backed embedding cache keyed by text hash."""

    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npy"

    def get(self, key: str) -> torch.Tensor | None:
        path = self._path(key)
        if not path.exists():
            return None
        array = np.load(path)
        return torch.tensor(array, dtype=torch.float32)

    def set(self, key: str, value: torch.Tensor) -> None:
        path = self._path(key)
        np.save(path, value.detach().cpu().numpy())
