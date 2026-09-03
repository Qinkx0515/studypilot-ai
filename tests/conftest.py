from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.services.documents import DocumentService
from app.services.embeddings import EmbeddingService
from app.services.knowledge_graph import KnowledgeGraphService
from app.services.llm import LLMService
from app.storage import Storage


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    return Settings(
        base_dir=tmp_path,
        db_path=tmp_path / "studypilot.db",
        upload_dir=upload_dir,
        config_path=tmp_path / "missing-config.json",
        offline=True,
        min_confidence=0.28,
        max_rewrites=1,
        parent_chunk_size=700,
        child_chunk_size=220,
        child_overlap=30,
    )


@pytest.fixture
def storage(settings: Settings) -> Storage:
    return Storage(settings.db_path)


@pytest.fixture
def document_service(settings: Settings, storage: Storage) -> DocumentService:
    embeddings = EmbeddingService(settings.embed, offline=True)
    llm = LLMService(settings.chat, offline=True)
    return DocumentService(settings, storage, embeddings, KnowledgeGraphService(storage, llm))


def ingest_markdown(storage: Storage, document_service: DocumentService, *, name: str = "RAG 学习库"):
    kb = storage.create_knowledge_base(name, "用于测试混合检索")
    content = b"""# Hybrid Retrieval\n\nBM25 retrieves exact keywords and dense embeddings retrieve semantic meaning.\n\n## RRF\n\nReciprocal Rank Fusion combines BM25 and Dense rankings without calibrating scores.\n\n## Reliability\n\nLow confidence triggers query rewriting, clarification, or refusal with source citations.\n"""
    document, created = document_service.register(kb["id"], "rag-notes.md", "text/markdown", content)
    assert created
    document_service.ingest(document["id"], document["filename"], content)
    return kb, document
