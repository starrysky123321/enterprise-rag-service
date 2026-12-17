"""Small, opt-in pre-generation rejector. No training data or pickle at runtime."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from src.rag.models import RetrievedChunk

FEATURES = ("top_cosine", "gap", "top_to_fifth", "shared_best", "shared_fraction", "diversity")


def features(hits: list[RetrievedChunk]) -> tuple[float, ...]:
    # Both service stores return 1/(1+squared L2). Unit embeddings are required.
    hits = hits[:8]
    scores = []
    joint = []
    for chunk in hits:
        raw = chunk.raw_scores or {}
        value = raw.get("dense")
        if value is not None and math.isfinite(value) and 0.2 <= value <= 1:
            scores.append(1.5 - 0.5 / value)
            joint.append(len(raw) > 1)
    scores.sort(reverse=True)
    if not scores:
        return ()
    return (
        scores[0],
        scores[0] - scores[min(1, len(scores) - 1)],
        scores[0] - scores[min(4, len(scores) - 1)],
        float(joint[0]),
        sum(joint) / len(hits),
        len({h.doc_id for h in hits}) / len(hits),
    )


@dataclass(frozen=True)
class AnswerabilityGate:
    weights: tuple[float, ...]
    intercept: float
    threshold: float

    @classmethod
    def load(cls, path: str) -> AnswerabilityGate:
        params = json.loads(Path(path).read_text(encoding="utf8"))
        weights = tuple(float(v) for v in params["weights"])
        bias, cut = float(params["intercept"]), float(params["threshold"])
        if (
            params["features"] != list(FEATURES)
            or len(weights) != len(FEATURES)
            or not 0 < cut < 1
            or not all(map(math.isfinite, (*weights, bias)))
        ):
            raise ValueError("Invalid answerability calibration")
        return cls(weights, bias, cut)

    def probability(self, hits: list[RetrievedChunk]) -> float:
        x = features(hits)
        if not x:
            return 0.0
        logit = self.intercept + sum(w * v for w, v in zip(self.weights, x, strict=True))
        return 1 / (1 + math.exp(-max(-60, min(60, logit))))
