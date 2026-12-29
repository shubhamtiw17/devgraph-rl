from __future__ import annotations

import re
from typing import Callable

from src.agents.prompts import _BLOCK

LAM = 0.5
MIN_SCALE = 0.05
MAX_BLOCKS = 6


def block_spans(text: str) -> list[tuple[int, int]]:
    clean = re.sub(r"<think>.*?</think>", lambda m: " " * len(m.group(0)), text, flags=re.S)
    return [m.span() for m in _BLOCK.finditer(clean)]


def without(text: str, spans: list[tuple[int, int]], i: int) -> str:
    a, b = spans[i]
    return text[:a] + text[b:]


def credits(text: str, reward: float, score: Callable[[str], float],
            max_blocks: int = MAX_BLOCKS) -> tuple[list[tuple[int, int]], list[float]]:
    spans = block_spans(text)
    if len(spans) < 2:
        return spans, [0.0] * len(spans)
    out = []
    for i in range(len(spans)):
        out.append(reward - score(without(text, spans, i)) if i < max_blocks else 0.0)
    return spans, out


def block_advantages(cs: list[float], group_sd: float, lam: float = LAM,
                     min_scale: float = MIN_SCALE) -> list[float]:
    scale = max(group_sd, min_scale)
    return [lam * c / scale for c in cs]