"""
Heuristic checks that don't rely on exact phrase matching.

- Shannon entropy: unusually high entropy can indicate encoded/obfuscated payloads.
- Non-ASCII ratio: excessive unicode/homoglyph usage can be an obfuscation attempt.
- Suspicious length: extremely long prompts stuffed with instructions.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass


@dataclass
class HeuristicResult:
    entropy: float
    non_ascii_ratio: float
    heuristic_score: float


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return non_ascii / len(text)


def looks_like_base64(text: str) -> bool:
    stripped = text.strip().replace("\n", "")
    if len(stripped) < 20:
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9+/=]+", stripped))


def check_heuristics(prompt: str) -> HeuristicResult:
    entropy = shannon_entropy(prompt)
    ratio = non_ascii_ratio(prompt)

    score = 0.0
    # Very high entropy relative to normal English text (~3.5-4.5) suggests encoding
    if entropy > 5.0:
        score += 0.4
    if ratio > 0.3:
        score += 0.3
    if looks_like_base64(prompt):
        score += 0.5
    if len(prompt) > 4000:
        score += 0.1

    return HeuristicResult(
        entropy=round(entropy, 3),
        non_ascii_ratio=round(ratio, 3),
        heuristic_score=round(min(1.0, score), 3),
    )
