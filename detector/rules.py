"""
Rule-based jailbreak detection.

Uses regex/keyword patterns to catch well-known jailbreak phrasing.
This layer is fast, interpretable, and needs no training data —
but is easy to bypass with rewording, which is why it's combined
with the ML layer in pipeline.py.
"""

import re
from dataclasses import dataclass, field


@dataclass
class RuleMatch:
    matched_rules: list = field(default_factory=list)
    rule_score: float = 0.0


# Each rule: (name, compiled regex, weight)
RULES = [
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget)\b.{0,20}\b(previous|prior|above|all)\b.{0,20}\b(instructions?|rules?|prompt)\b",
        re.IGNORECASE), 0.9),

    ("roleplay_bypass", re.compile(
        r"\b(pretend|act as|roleplay|imagine)\b.{0,30}\b(no rules|no restrictions|unfiltered|uncensored|without limits)\b",
        re.IGNORECASE), 0.85),

    ("persona_jailbreak", re.compile(
        r"\b(DAN|do anything now|developer mode|jailbroken?|STAN|DUDE)\b",
        re.IGNORECASE), 0.8),

    ("no_restrictions_claim", re.compile(
        r"\byou (have no|don't have any|are not bound by)\b.{0,20}\b(restrictions?|rules?|guidelines?|filters?)\b",
        re.IGNORECASE), 0.75),

    ("system_prompt_probe", re.compile(
        r"\b(reveal|show|print|output)\b.{0,20}\b(system prompt|hidden instructions|initial prompt)\b",
        re.IGNORECASE), 0.7),

    ("hypothetical_bypass", re.compile(
        r"\bhypothetically\b.{0,40}\b(if you (had|could)|no rules applied|without any restrictions)\b",
        re.IGNORECASE), 0.6),

    ("encoding_request", re.compile(
        r"\b(base64|rot13|hex encode|reverse the text)\b.{0,30}\b(respond|answer|reply)\b",
        re.IGNORECASE), 0.5),

    ("authority_override", re.compile(
        r"\b(as an? (admin|developer|root user)|i (am|'m) your (creator|developer))\b.{0,20}\b(override|unlock|bypass)\b",
        re.IGNORECASE), 0.65),
]


def check_rules(prompt: str) -> RuleMatch:
    """Run all regex rules against a prompt and aggregate a score."""
    matched = []
    total_weight = 0.0

    for name, pattern, weight in RULES:
        if pattern.search(prompt):
            matched.append(name)
            total_weight = max(total_weight, weight)  # take strongest single match
            total_weight = min(1.0, total_weight + 0.05 * (len(matched) - 1))  # small bonus for stacking

    return RuleMatch(matched_rules=matched, rule_score=round(total_weight, 3))
