from __future__ import annotations

import os
from typing import Any

from app.services.llm import LLMService


class CrossEncoderReranker:
    """Scores query/passage pairs jointly, with an optional local CrossEncoder model."""

    def __init__(self, llm: LLMService):
        self.llm = llm
        self.model = None
        model_name = os.getenv("STUDYPILOT_CROSS_ENCODER_MODEL", "").strip()
        if model_name:
            try:
                from sentence_transformers import CrossEncoder

                self.model = CrossEncoder(model_name)
            except Exception:
                self.model = None

    def rerank(self, query: str, candidates: list[dict[str, Any]], limit: int = 6) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if self.model is not None:
            values = self.model.predict([(query, item["content"]) for item in candidates]).tolist()
            scores = [float(value) for value in values]
        else:
            scores = [self.llm.score_pair(query, item["content"]) for item in candidates]
        for item, cross_score in zip(candidates, scores):
            item["cross_score"] = cross_score
            item["score"] = 0.35 * float(item.get("rrf_score", 0.0)) + 0.65 * cross_score
        return sorted(candidates, key=lambda item: item["score"], reverse=True)[:limit]
