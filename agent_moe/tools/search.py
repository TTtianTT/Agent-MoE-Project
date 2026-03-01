"""Search interface for future web-search support."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256

from agent_moe.core.types import SearchConfig, SearchResult
from agent_moe.memory.cache import JsonCache


class WebSearchTool:
    """Search abstraction with a disabled-by-default stub backend."""

    def __init__(self, config: SearchConfig) -> None:
        self.config = config
        self.cache = JsonCache(config.cache_dir)

    def search(self, query: str) -> list[SearchResult]:
        """Return search results when enabled, otherwise an empty list."""

        cache_key = sha256(query.encode("utf-8")).hexdigest()
        cached = self.cache.get(cache_key)
        if cached is not None:
            return [SearchResult(**entry) for entry in cached.get("results", [])]

        if not self.config.enabled:
            self.cache.set(cache_key, {"results": [], "enabled": False})
            return []

        results: list[SearchResult] = []
        self.cache.set(cache_key, {"results": [asdict(result) for result in results], "enabled": True})
        return results
