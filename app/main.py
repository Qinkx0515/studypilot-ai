from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import StudyAgent
from app.config import Settings
from app.evaluate import run_dataset
from app.schemas import ChatRequest, EvalRequest, FeedbackCreate, KnowledgeBaseCreate, KnowledgeBaseUpdate, SessionCreate, SessionMount, WebsiteImportRequest
from app.services.documents import DocumentService
from app.services.embeddings import EmbeddingService
from app.services.indexes import build_index
from app.services.knowledge_graph import KnowledgeGraphService
from app.services.llm import LLMService
from app.services.observability import Observability
from app.services.reranker import CrossEncoderReranker
from app.services.retrieval import HybridRetriever
from app.services.websites import WebsiteFetchError
from app.storage import Storage


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    storage = Storage(settings.db_path)
    embeddings = EmbeddingService(settings.embed, offline=settings.offline)
    llm = LLMService(settings.chat, offline=settings.offline)
    graph_service = KnowledgeGraphService(storage, llm)
    documents = DocumentService(settings, storage, embeddings, graph_service)
    vector_index = build_index(settings, storage)
    retriever = HybridRetriever(storage, embeddings, vector_index, CrossEncoderReranker(llm))
    agent = StudyAgent(settings, storage, retriever, llm, Observability())

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield

    app = FastAPI(title="StudyPilot AI", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.storage = storage
    app.state.documents = documents
    app.state.agent = agent

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "config": settings.public_summary(), "stats": storage.stats()}

    @app.get("/api/knowledge-bases")
    def list_knowledge_bases():
        return storage.list_knowledge_bases()

    @app.post("/api/knowledge-bases", status_code=201)
    def create_knowledge_base(payload: KnowledgeBaseCreate):
        try:
            return storage.create_knowledge_base(payload.name, payload.description)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "知识库名称已存在") from exc

    @app.patch("/api/knowledge-bases/{kb_id}")
    def update_knowledge_base(kb_id: str, payload: KnowledgeBaseUpdate):
        try:
            return storage.update_knowledge_base(kb_id, payload.name, payload.description)
        except KeyError as exc:
            raise HTTPException(404, "知识库不存在") from exc
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "知识库名称已存在") from exc

    @app.delete("/api/knowledge-bases/{kb_id}", status_code=204)
    def delete_knowledge_base(kb_id: str):
        try:
            storage.delete_knowledge_base(kb_id)
        except KeyError as exc:
            raise HTTPException(404, "知识库不存在") from exc

    @app.get("/api/knowledge-bases/{kb_id}/documents")
    def list_documents(kb_id: str):
        try:
            storage.get_knowledge_base(kb_id)
        except KeyError as exc:
            raise HTTPException(404, "知识库不存在") from exc
        return storage.list_documents(kb_id)

    @app.post("/api/knowledge-bases/{kb_id}/documents", status_code=202)
    async def upload_document(kb_id: str, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
        try:
            storage.get_knowledge_base(kb_id)
        except KeyError as exc:
            raise HTTPException(404, "知识库不存在") from exc
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".pdf", ".md", ".markdown", ".txt", ".html", ".htm"}:
            raise HTTPException(415, "仅支持 PDF、Markdown、TXT 和 HTML 文件")
        data = await file.read()
        if not data:
            raise HTTPException(400, "文件为空")
        try:
            document, created = documents.register(kb_id, file.filename or "document.txt", file.content_type or "application/octet-stream", data)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(409, "文件已存在") from exc
        if created:
            background_tasks.add_task(documents.ingest, document["id"], document["filename"], data)
        return {**document, "duplicate": not created}

    @app.post("/api/knowledge-bases/{kb_id}/websites", status_code=202)
    def import_website(kb_id: str, payload: WebsiteImportRequest, background_tasks: BackgroundTasks):
        try:
            storage.get_knowledge_base(kb_id)
        except KeyError as exc:
            raise HTTPException(404, "知识库不存在") from exc
        try:
            document, created, data = documents.register_website(kb_id, payload.url)
        except WebsiteFetchError as exc:
            raise HTTPException(422, str(exc)) from exc
        if created:
            background_tasks.add_task(documents.ingest, document["id"], document["filename"], data)
        return {**document, "duplicate": not created}

    @app.get("/api/documents/{document_id}")
    def get_document(document_id: str):
        try:
            document = storage.get_document(document_id)
        except KeyError as exc:
            raise HTTPException(404, "文档不存在") from exc
        return {**document, "events": storage.list_processing_events(document_id)}

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: str):
        try:
            documents.vector_index.delete_document(document_id)
            storage.delete_document(document_id)
        except KeyError as exc:
            raise HTTPException(404, "文档不存在") from exc

    @app.get("/api/sessions")
    def list_sessions():
        return storage.list_sessions()

    @app.post("/api/sessions", status_code=201)
    def create_session(payload: SessionCreate):
        return storage.create_session(payload.title, payload.knowledge_base_ids)

    @app.put("/api/sessions/{session_id}/knowledge-bases")
    def mount_session(session_id: str, payload: SessionMount):
        try:
            return storage.mount_session(session_id, payload.knowledge_base_ids)
        except KeyError as exc:
            raise HTTPException(404, "会话不存在") from exc

    @app.get("/api/sessions/{session_id}/messages")
    def list_messages(session_id: str):
        try:
            storage.get_session(session_id)
        except KeyError as exc:
            raise HTTPException(404, "会话不存在") from exc
        return storage.list_messages(session_id)

    @app.post("/api/chat")
    def chat(payload: ChatRequest):
        return agent.run(query=payload.query, knowledge_base_ids=payload.knowledge_base_ids,
                         mode=payload.mode, session_id=payload.session_id)

    @app.post("/api/chat/stream")
    async def chat_stream(payload: ChatRequest):
        def next_event(iterator):
            try:
                return next(iterator)
            except StopIteration:
                return None

        async def generate():
            iterator = agent.stream(query=payload.query, knowledge_base_ids=payload.knowledge_base_ids,
                                    mode=payload.mode, session_id=payload.session_id)
            while True:
                event = await asyncio.to_thread(next_event, iterator)
                if event is None:
                    break
                yield f"event: {event['event']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
        return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/api/graph")
    def graph(knowledge_base_ids: str = "", document_id: str | None = None, limit: int = 500):
        kb_ids = [item for item in knowledge_base_ids.split(",") if item]
        return storage.graph(kb_ids, document_id=document_id, limit=min(max(limit, 1), 1500))

    @app.post("/api/feedback", status_code=201)
    def feedback(payload: FeedbackCreate):
        try:
            return storage.add_feedback(payload.message_id, payload.rating, payload.comment)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(404, "回答消息不存在") from exc

    @app.post("/api/evaluations/run")
    def run_evaluation(payload: EvalRequest):
        try:
            return run_dataset(settings, payload.dataset_path, payload.k, payload.run_ragas)
        except FileNotFoundError as exc:
            raise HTTPException(404, "评测数据集不存在") from exc

    return app


app = create_app()
