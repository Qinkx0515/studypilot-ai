from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)


class KnowledgeBaseUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    description: str | None = Field(default=None, max_length=500)


class SessionCreate(BaseModel):
    title: str = Field(default="新学习会话", max_length=120)
    knowledge_base_ids: list[str] = Field(default_factory=list)


class SessionMount(BaseModel):
    knowledge_base_ids: list[str]


class WebsiteImportRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None
    knowledge_base_ids: list[str] = Field(default_factory=list)
    mode: Literal["qa", "quiz", "plan"] = "qa"
    stream: bool = True


class FeedbackCreate(BaseModel):
    message_id: str
    rating: Literal[-1, 0, 1]
    comment: str = Field(default="", max_length=1000)


class EvalRequest(BaseModel):
    dataset_path: str = "evals/golden_cases.json"
    k: int = Field(default=5, ge=1, le=50)
    run_ragas: bool = False
