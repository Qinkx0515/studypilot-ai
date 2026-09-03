from __future__ import annotations

import math
from collections import Counter
from typing import Any

from app.services.embeddings import EmbeddingService, tokens
from app.services.reranker import CrossEncoderReranker
from app.storage import Storage


def reciprocal_rank_fusion(rankings: list[list[dict[str, Any]]], k: int = 60) -> list[dict[str, Any]]:
    fused: dict[str, float] = {}
    source_scores: dict[str, dict[str, float]] = {}
    for source_index, ranking in enumerate(rankings):
        for rank, item in enumerate(ranking, 1):
            chunk_id = item["chunk_id"]
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
            source_scores.setdefault(chunk_id, {})[f"source_{source_index}"] = float(item.get("score", 0.0))
    return [
        {"chunk_id": chunk_id, "rrf_score": score / max(1, len(rankings)), **source_scores[chunk_id]}
        for chunk_id, score in sorted(fused.items(), key=lambda value: value[1], reverse=True)
    ]


def python_bm25(query: str, chunks: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    query_terms = tokens(query)
    if not query_terms or not chunks:
        return []
    docs = [tokens(chunk["content"]) for chunk in chunks]
    avg_len = sum(map(len, docs)) / max(1, len(docs))
    document_frequency = Counter(term for terms in docs for term in set(terms))
    scored: list[dict[str, Any]] = []
    k1, b = 1.5, 0.75
    for chunk, terms in zip(chunks, docs):
        frequencies = Counter(terms)
        score = 0.0
        for term in query_terms:
            df = document_frequency.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            tf = frequencies[term]
            denom = tf + k1 * (1 - b + b * len(terms) / max(1.0, avg_len))
            score += idf * (tf * (k1 + 1)) / denom
        if score > 0:
            scored.append({"chunk_id": chunk["id"], "score": score})
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit]


class HybridRetriever:
    def __init__(self, storage: Storage, embeddings: EmbeddingService, vector_index: Any,
                 reranker: CrossEncoderReranker):
        self.storage = storage
        self.embeddings = embeddings
        self.vector_index = vector_index
        self.reranker = reranker

    def retrieve(self, query: str, kb_ids: list[str], *, fetch_k: int = 18, final_k: int = 6) -> list[dict[str, Any]]:
        chunks = self.storage.all_child_chunks(kb_ids)
        bm25 = python_bm25(query, chunks, fetch_k)
        query_vector = self.embeddings.embed_query(query)
        dense = self.vector_index.search(query_vector, kb_ids, fetch_k)
        fused = reciprocal_rank_fusion([bm25, dense])
        details = {item["id"]: item for item in chunks}
        candidates: list[dict[str, Any]] = []
        for item in fused[:fetch_k]:
            if item["chunk_id"] in details:
                candidates.append({**details[item["chunk_id"]], **item})
        return self.reranker.rerank(query, candidates, final_k)

    @staticmethod
    def confidence(results: list[dict[str, Any]]) -> float:
        if not results:
            return 0.0
        top = max(0.0, min(1.0, float(results[0].get("cross_score", 0.0))))
        agreement = 1.0 if "source_0" in results[0] and "source_1" in results[0] else 0.35
        coverage = min(1.0, len(results) / 3)
        return round(0.62 * top + 0.23 * agreement + 0.15 * coverage, 4)
