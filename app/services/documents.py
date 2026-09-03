from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.config import Settings
from app.services.chunking import build_parent_child_chunks
from app.services.embeddings import EmbeddingService
from app.services.indexes import build_index
from app.services.knowledge_graph import KnowledgeGraphService
from app.services.parsing import parse_document
from app.services.websites import WebsiteFetcher
from app.storage import Storage


class DocumentService:
    def __init__(self, settings: Settings, storage: Storage, embeddings: EmbeddingService,
                 graph_service: KnowledgeGraphService):
        self.settings = settings
        self.storage = storage
        self.embeddings = embeddings
        self.graph_service = graph_service
        self.vector_index = build_index(settings, storage)
        self.website_fetcher = WebsiteFetcher()

    def register(self, kb_id: str, filename: str, media_type: str, data: bytes,
                 source_uri: str = "") -> tuple[dict[str, Any], bool]:
        digest = hashlib.sha256(data).hexdigest()
        existing = self.storage.find_document_by_hash(kb_id, digest)
        if existing:
            return existing, False
        document = self.storage.create_document(kb_id, Path(filename).name, media_type, digest, source_uri)
        target = self.settings.upload_dir / document["id"]
        target.mkdir(parents=True, exist_ok=True)
        (target / Path(filename).name).write_bytes(data)
        return document, True

    def register_website(self, kb_id: str, url: str) -> tuple[dict[str, Any], bool, bytes]:
        fetched = self.website_fetcher.fetch(url)
        document, created = self.register(
            kb_id, fetched.filename, fetched.media_type, fetched.data, source_uri=fetched.url
        )
        return document, created, fetched.data

    def ingest(self, document_id: str, filename: str, data: bytes) -> dict[str, Any]:
        document = self.storage.get_document(document_id)

        def event(stage: str, detail: str, progress: float) -> None:
            self.storage.add_processing_event(document_id, stage, detail, progress)
            self.storage.set_document_status(document_id, stage)

        try:
            event("parsing", "正在解析文档结构", 0.12)
            sections = parse_document(
                filename, data, source_url=document.get("source_uri") or None,
                media_type=document.get("media_type") or "",
            )
            full_text = "\n\n".join(section.text for section in sections)
            event("chunking", "正在生成父块和检索子块", 0.32)
            result = build_parent_child_chunks(
                sections,
                document_id=document_id,
                knowledge_base_id=document["knowledge_base_id"],
                filename=filename,
                parent_size=self.settings.parent_chunk_size,
                child_size=self.settings.child_chunk_size,
                child_overlap=self.settings.child_overlap,
            )
            event("embedding", f"正在向量化 {len(result.children)} 个子块", 0.52)
            vectors: list[list[float]] = []
            batch_size = 16
            for start in range(0, len(result.children), batch_size):
                batch = result.children[start : start + batch_size]
                vectors.extend(self.embeddings.embed([item["content"] for item in batch]))
            for child, vector in zip(result.children, vectors):
                child["embedding"] = json.dumps(vector, separators=(",", ":"))
            self.storage.replace_document_chunks(document_id, result.parents, result.children)
            event("indexing", "正在写入混合检索索引", 0.72)
            self.vector_index.upsert(result.children, vectors)
            event("graphing", "正在抽取实体和关系", 0.84)
            edge_count = self.graph_service.build_for_document(document_id, result.parents)
            self.storage.set_document_status(
                document_id, "ready", char_count=len(full_text), parent_count=len(result.parents), child_count=len(result.children)
            )
            self.storage.add_processing_event(document_id, "ready", f"索引完成，生成 {edge_count} 条图谱关系", 1.0)
        except Exception as exc:
            self.storage.set_document_status(document_id, "failed", error=str(exc))
            self.storage.add_processing_event(document_id, "failed", str(exc), 1.0)
            raise
        return self.storage.get_document(document_id)
