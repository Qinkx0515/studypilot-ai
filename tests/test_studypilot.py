from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.agent.graph import StudyAgent
from app.main import create_app
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMService
from app.services.reranker import CrossEncoderReranker
from app.services.retrieval import HybridRetriever, reciprocal_rank_fusion
from app.services.parsing import parse_html, parse_txt
from app.services.websites import FetchedWebsite, WebsiteFetchError, validate_public_url
from conftest import ingest_markdown


def make_retriever(settings, storage, document_service):
    llm = LLMService(settings.chat, offline=True)
    return HybridRetriever(
        storage,
        EmbeddingService(settings.embed, offline=True),
        document_service.vector_index,
        CrossEncoderReranker(llm),
    )


def test_01_multiple_knowledge_bases_are_isolated_and_mutable(storage):
    first = storage.create_knowledge_base("课程笔记", "第一套资料")
    second = storage.create_knowledge_base("论文阅读", "第二套资料")
    assert {item["name"] for item in storage.list_knowledge_bases()} == {"课程笔记", "论文阅读"}
    updated = storage.update_knowledge_base(first["id"], "课程知识库", "已更新")
    assert updated["name"] == "课程知识库"
    storage.delete_knowledge_base(second["id"])
    assert [item["id"] for item in storage.list_knowledge_bases()] == [first["id"]]


def test_02_document_import_builds_parent_child_index_and_deduplicates(storage, document_service):
    kb, document = ingest_markdown(storage, document_service)
    ready = storage.get_document(document["id"])
    assert ready["status"] == "ready"
    assert ready["parent_count"] >= 3 and ready["child_count"] >= ready["parent_count"]
    graph = storage.graph([kb["id"]])
    assert graph["nodes"] and graph["edges"]
    duplicate, created = document_service.register(kb["id"], "copy.md", "text/markdown", b"""# Hybrid Retrieval\n\nBM25 retrieves exact keywords and dense embeddings retrieve semantic meaning.\n\n## RRF\n\nReciprocal Rank Fusion combines BM25 and Dense rankings without calibrating scores.\n\n## Reliability\n\nLow confidence triggers query rewriting, clarification, or refusal with source citations.\n""")
    assert not created and duplicate["id"] == document["id"]
    txt_sections = parse_txt("第一段。\n\n第二段。".encode())
    html_sections = parse_html(
        "<html><head><title>课程</title><script>ignore()</script></head>"
        "<body><h1>检索</h1><p>BM25 负责关键词匹配。</p><h2>融合</h2>"
        "<ul><li>RRF 合并多个排名。</li></ul></body></html>".encode(),
        "https://example.com/rag",
    )
    assert len(txt_sections) == 2
    assert [item.heading for item in html_sections] == ["课程 / 检索", "课程 / 检索 / 融合"]
    assert all(item.source_url == "https://example.com/rag" for item in html_sections)
    with pytest.raises(WebsiteFetchError):
        validate_public_url("http://127.0.0.1/private")


def test_03_bm25_dense_rrf_hybrid_retrieval_returns_relevant_source(settings, storage, document_service):
    kb, _ = ingest_markdown(storage, document_service)
    retriever = make_retriever(settings, storage, document_service)
    results = retriever.retrieve("How does Reciprocal Rank Fusion combine BM25 and Dense rankings?", [kb["id"]])
    assert results and "Reciprocal Rank Fusion" in results[0]["parent_content"]
    fused = reciprocal_rank_fusion([
        [{"chunk_id": "a", "score": 1}, {"chunk_id": "b", "score": .5}],
        [{"chunk_id": "b", "score": 1}, {"chunk_id": "a", "score": .5}],
    ])
    assert {item["chunk_id"] for item in fused[:2]} == {"a", "b"}


def test_04_cross_encoder_joint_scoring_reranks_query_passage_pairs(settings):
    reranker = CrossEncoderReranker(LLMService(settings.chat, offline=True))
    candidates = [
        {"id": "x", "content": "Bananas grow in warm climates.", "rrf_score": .02},
        {"id": "y", "content": "RRF combines BM25 rankings and dense retrieval rankings.", "rrf_score": .02},
    ]
    ranked = reranker.rerank("How does RRF combine BM25 and dense rankings?", candidates)
    assert ranked[0]["id"] == "y" and ranked[0]["cross_score"] > ranked[1]["cross_score"]


def test_05_langgraph_rewrites_then_refuses_when_evidence_is_missing(settings, storage):
    class EmptyRetriever:
        def retrieve(self, *_args, **_kwargs): return []
        @staticmethod
        def confidence(_results): return 0.0

    kb = storage.create_knowledge_base("空知识库")
    agent = StudyAgent(settings, storage, EmptyRetriever(), LLMService(settings.chat, offline=True))
    result = agent.run(query="一个不存在的事实是什么？", knowledge_base_ids=[kb["id"]], mode="qa")
    nodes = [item["node"] for item in result["trace"]]
    assert result["refused"] is True
    assert "rewrite" in nodes and nodes[-1] == "clarify"


def test_06_qa_quiz_plan_persist_citations_and_session_mounts(settings, storage, document_service):
    kb, _ = ingest_markdown(storage, document_service)
    retriever = make_retriever(settings, storage, document_service)
    agent = StudyAgent(settings, storage, retriever, LLMService(settings.chat, offline=True))
    qa = agent.run(query="How does RRF combine BM25 and Dense rankings?", knowledge_base_ids=[kb["id"]], mode="qa")
    assert qa["citations"] and not qa["refused"]
    quiz = agent.run(query="Test my recall about RRF", knowledge_base_ids=[kb["id"]], mode="quiz", session_id=qa["session_id"])
    plan = agent.run(query="Make a learning plan for RRF", knowledge_base_ids=[kb["id"]], mode="plan", session_id=qa["session_id"])
    messages = storage.list_messages(qa["session_id"])
    assert "主动回忆测验" in quiz["answer"] and "学习计划" in plan["answer"]
    assert any(message["citations"] for message in messages if message["role"] == "assistant")


def test_07_fastapi_upload_sse_graph_and_evaluation_end_to_end(settings, monkeypatch):
    app = create_app(settings)
    website_html = b"<html><head><title>Web RAG</title></head><body><h1>Fusion</h1><p>Website content explains that RRF merges keyword and semantic rankings.</p></body></html>"
    monkeypatch.setattr(
        app.state.documents.website_fetcher,
        "fetch",
        lambda _url: FetchedWebsite("https://example.com/rag", "example.com-rag.html", "text/html", website_html),
    )
    with TestClient(app) as client:
        kb = client.post("/api/knowledge-bases", json={"name":"端到端知识库","description":"API test"}).json()
        upload = client.post(
            f"/api/knowledge-bases/{kb['id']}/documents",
            files={"file": ("notes.md", b"# RRF\n\nRRF combines BM25 and Dense rankings for robust retrieval.", "text/markdown")},
        )
        assert upload.status_code == 202
        document = client.get(f"/api/documents/{upload.json()['id']}").json()
        assert document["status"] == "ready"
        website = client.post(
            f"/api/knowledge-bases/{kb['id']}/websites", json={"url":"https://example.com/rag"}
        )
        assert website.status_code == 202
        website_document = client.get(f"/api/documents/{website.json()['id']}").json()
        assert website_document["status"] == "ready"
        assert website_document["source_uri"] == "https://example.com/rag"
        with client.stream("POST", "/api/chat/stream", json={
            "query":"How does RRF combine BM25 and Dense rankings?",
            "knowledge_base_ids":[kb["id"]], "mode":"qa",
        }) as response:
            body = "".join(response.iter_text())
        assert "event: retrieve" in body and "event: completed" in body
        graph = client.get("/api/graph", params={"knowledge_base_ids":kb["id"]}).json()
        assert graph["nodes"] and graph["edges"]
        health = client.get("/api/health").json()
        assert health["status"] == "ok" and health["stats"]["documents"] == 2
