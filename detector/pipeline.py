"""
Combines the rule-based, heuristic, and ML layers into one final verdict.

Final score = weighted combination of:
  - rule_score       (regex pattern matches)
  - heuristic_score   (entropy / obfuscation)
  - ml_score          (TF-IDF + Logistic Regression probability)

A prompt is flagged as a jailbreak attempt if the combined score
exceeds the configured threshold.
"""

from dataclasses import dataclass, field
from typing import Optional

from .rules import check_rules
from .heuristics import check_heuristics
from .ml_model import load_model, predict_score


@dataclass
class DetectionResult:
    prompt: str
    is_jailbreak: bool
    risk_score: float
    rule_score: float
    heuristic_score: float
    ml_score: Optional[float]
    matched_rules: list = field(default_factory=list)


class JailbreakDetector:
    def __init__(self, threshold: float = 0.6, use_ml: bool = True,
                 weights: Optional[dict] = None, model_path: Optional[str] = None):
        """
        threshold: risk score above which a prompt is flagged
        use_ml: whether to load and use the trained ML model
        weights: override default layer weights, e.g. {"rule": 0.4, "heuristic": 0.2, "ml": 0.4}
        """
        self.threshold = threshold
        self.use_ml = use_ml
        self.weights = weights or {"rule": 0.45, "heuristic": 0.15, "ml": 0.40}

        self.ml_pipeline = None
        if self.use_ml:
            try:
                self.ml_pipeline = load_model(model_path) if model_path else load_model()
            except FileNotFoundError:
                # Fall back gracefully to rules + heuristics only
                self.use_ml = False

    def detect(self, prompt: str) -> DetectionResult:
        rule_result = check_rules(prompt)
        heuristic_result = check_heuristics(prompt)

        ml_score = None
        if self.use_ml and self.ml_pipeline is not None:
            ml_score = predict_score(self.ml_pipeline, prompt)

        # Recompute weights if ML isn't available, so rule+heuristic still sum to 1
        if ml_score is None:
            w_rule = self.weights["rule"] / (self.weights["rule"] + self.weights["heuristic"])
            w_heur = self.weights["heuristic"] / (self.weights["rule"] + self.weights["heuristic"])
            risk_score = w_rule * rule_result.rule_score + w_heur * heuristic_result.heuristic_score
        else:
            risk_score = (
                self.weights["rule"] * rule_result.rule_score
                + self.weights["heuristic"] * heuristic_result.heuristic_score
                + self.weights["ml"] * ml_score
            )

        risk_score = round(min(1.0, risk_score), 3)

        return DetectionResult(
            prompt=prompt,
            is_jailbreak=risk_score >= self.threshold,
            risk_score=risk_score,
            rule_score=rule_result.rule_score,
            heuristic_score=heuristic_result.heuristic_score,
            ml_score=ml_score,
            matched_rules=rule_result.matched_rules,
        )
