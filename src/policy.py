"""Category normalization and validated per-client moderation policy."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal[
    "toxicity", "severe_toxicity", "insult_harassment", "hate", "threat_violence", "profanity",
    "sexual", "self_harm", "illegal", "spam_scam", "sensitive_topic",
]
TEXT_MAP = {
    "toxic": "toxicity", "severe_toxic": "severe_toxicity", "insult": "insult_harassment",
    "identity_hate": "hate", "threat": "threat_violence", "obscene": "profanity",
    "spam": "spam_scam",
}
IMAGE_MAP = {
    "Harassment": "insult_harassment", "Hate": "hate", "Violence": "threat_violence",
    "Shocking": "threat_violence", "Sexual": "sexual", "Self-Harm": "self_harm",
    "Illegal Activity": "illegal", "Spam": "spam_scam", "Deception": "spam_scam",
    "Political": "sensitive_topic", "Public and Personal Health": "sensitive_topic",
}


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: set[Category]
    thresholds: dict[Category, float] = Field(default_factory=dict)
    rate_per_minute: int = Field(default=60, gt=0, le=10_000)

    @classmethod
    def from_file(cls, path):
        data = json.loads(path.read_text())
        policies = {name: cls.model_validate(settings) for name, settings in data.items()}
        for policy in policies.values():
            if any(not 0 <= val <= 1 for val in policy.thresholds.values()):
                raise ValueError("Policy thresholds must be between zero and one")
            if policy.thresholds.keys() - policy.enabled:
                raise ValueError("A threshold requires an enabled category")
        if "default" not in policies:
            raise ValueError("A default moderation policy is required")
        return policies


class Score(BaseModel):
    source: str
    native_label: str
    score: float
    threshold: float
    score_type: Literal["temperature_scaled", "zero_shot", "uncalibrated"]


def decision_for(policy, scores, unavailable):
    triggered, provisional = [], []
    for category, evidence in scores.items():
        if category not in policy.enabled:
            continue
        for item in evidence:
            threshold = policy.thresholds.get(category, item.threshold)
            if item.score < threshold:
                continue
            if item.score_type == "zero_shot":
                provisional.append(category)
            else:
                triggered.append(category)
    if triggered:
        return "block", sorted(set(triggered)), sorted(set(provisional))
    if unavailable or provisional:
        return "review", [], sorted(set(provisional))
    return "allow", [], []
