"""Heuristic compression for task-level memory summaries."""

from __future__ import annotations

from agent_moe.core.types import MemoryItem


class MemoryCompressor:
    """Deterministic compressor that preserves high-value memory items."""

    def compress(self, items: list[MemoryItem], existing_summary: str, max_chars: int) -> str:
        """Create a bounded summary from memory items."""

        ranked = sorted(
            items,
            key=lambda item: (item.importance, item.last_accessed_at, item.created_at),
            reverse=True,
        )
        lines: list[str] = []
        if existing_summary:
            lines.append(existing_summary.strip())

        for item in ranked:
            line = f"- [{item.source}] {item.content.strip()}"
            if len("\n".join(lines + [line])) > max_chars:
                break
            lines.append(line)

        summary = "\n".join(lines).strip()
        if len(summary) <= max_chars:
            return summary
        return summary[: max(0, max_chars - 3)].rstrip() + "..."
