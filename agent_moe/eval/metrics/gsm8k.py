"""GSM8K metric helpers."""

from __future__ import annotations

import re


def extract_gsm8k_answer(text: str) -> str:
    """Extract the final numeric answer from GSM8K-style output."""

    if "####" in text:
        text = text.split("####")[-1]
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return text.strip().lower()
    return matches[-1].replace(",", "").strip()


def gsm8k_accuracy(prediction: str, answer: str) -> float:
    """Return exact numeric accuracy for GSM8K."""

    return float(extract_gsm8k_answer(prediction) == extract_gsm8k_answer(answer))
