"""HotpotQA metric helpers."""

from __future__ import annotations

import re
import string


def normalize_hotpotqa_answer(text: str) -> str:
    """Normalize free-form answers for exact-match scoring."""

    lowered = text.lower()
    without_punctuation = "".join(char for char in lowered if char not in string.punctuation)
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def hotpotqa_exact_match(prediction: str, answer: str) -> float:
    """Compute exact match for HotpotQA answers."""

    return float(normalize_hotpotqa_answer(prediction) == normalize_hotpotqa_answer(answer))
