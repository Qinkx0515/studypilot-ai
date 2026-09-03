from __future__ import annotations

import json
import uuid
from typing import Any

from app.config import Settings
from app.services.embeddings import cosine
from app.storage import Storage


class SQLiteVectorIndex:
    def __init__(self, storage: Storage):
        self.storage = storage

    def upsert(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> None:
        return None

    def delete_document(self, document_id: str) -> None:
        return None

    def search(self, vector: list[float], kb_ids: list[str], limit: int) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for chunk in self.storage.all_child_chunks(kb_ids):
            try:
                embedding = json.loads(chunk.get("embedding") or "[]")
            except json.JSONDecodeError:
                embedding = []
            scored.append({"chunk_id": chunk["id"], "score": cosine(vector, embedding)})
        return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit]


class QdrantVectorIndex:
    def __init__(self, settings: Settings):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise RuntimeError("Qdrant 模式需要安装 qdrant-client") from exc
        self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = settings.qdrant_collection
        self.Distance = Distance
        self.VectorParams = VectorParams

    def _ensure(self, dimensions: int) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=self.VectorParams(size=dimensions, distance=self.Distance.COSINE),
            )

    def upsert(self, chunks: list[dict[str, Any]], vectors: list[list[float]]) -> None:
        if not chunks:
            return
        from qdrant_client.models import PointStruct

        self._ensure(len(vectors[0]))
        self.client.upsert(
            self.collection,
            [PointStruct(id=str(uuid.UUID(hex=item["id"].replace("chunk_", "")[:32])), vector=vector,
                         payload={"chunk_id": item["id"], "knowledge_base_id": item["knowledge_base_id"],
                                  "document_id": item["document_id"]})
             for item, vector in zip(chunks, vectors)],
        )

    def delete_document(self, document_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, MatchValue, FilterSelector

        self.client.delete(
            self.collection,
            points_selector=FilterSelector(filter=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            )),
        )

    def search(self, vector: list[float], kb_ids: list[str], limit: int) -> list[dict[str, Any]]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        if not self.client.collection_exists(self.collection):
            return []
        found = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=Filter(must=[FieldCondition(key="knowledge_base_id", match=MatchAny(any=kb_ids))]),
            limit=limit,
        ).points
        return [{"chunk_id": item.payload["chunk_id"], "score": float(item.score)} for item in found]


def build_index(settings: Settings, storage: Storage):
    if settings.index_backend == "qdrant":
        return QdrantVectorIndex(settings)
    return SQLiteVectorIndex(storage)
