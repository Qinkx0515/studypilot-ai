from __future__ import annotations

from typing import Any, Iterator, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.services.llm import LLMService
from app.services.retrieval import HybridRetriever
from app.storage import Storage


class AgentState(TypedDict, total=False):
    original_query: str
    query: str
    knowledge_base_ids: list[str]
    mode: Literal["qa", "quiz", "plan"]
    attempt: int
    results: list[dict[str, Any]]
    confidence: float
    route: str
    answer: str
    refused: bool
    citations: list[dict[str, Any]]
    trace: list[dict[str, Any]]


NODE_LABELS = {
    "retrieve": "混合检索：BM25 + Dense + RRF",
    "grade": "相关性与置信度评分",
    "rewrite": "低置信度：改写查询后重试",
    "answer": "基于引用生成回答",
    "clarify": "证据不足：澄清或拒答",
}


class StudyAgent:
    def __init__(self, settings: Settings, storage: Storage, retriever: HybridRetriever, llm: LLMService,
                 observability: Any | None = None):
        self.settings = settings
        self.storage = storage
        self.retriever = retriever
        self.llm = llm
        self.observability = observability
        self.graph = self._build()

    @staticmethod
    def _trace(state: AgentState, node: str, detail: str) -> list[dict[str, Any]]:
        return [*(state.get("trace") or []), {"node": node, "label": NODE_LABELS[node], "detail": detail}]

    def _retrieve(self, state: AgentState) -> dict[str, Any]:
        results = self.retriever.retrieve(state["query"], state.get("knowledge_base_ids") or [])
        return {
            "results": results,
            "trace": self._trace(state, "retrieve", f"召回并重排 {len(results)} 个候选片段"),
        }

    def _grade(self, state: AgentState) -> dict[str, Any]:
        confidence = self.retriever.confidence(state.get("results") or [])
        if confidence >= self.settings.min_confidence:
            route = "answer"
        elif int(state.get("attempt") or 0) < self.settings.max_rewrites:
            route = "rewrite"
        else:
            route = "clarify"
        return {
            "confidence": confidence,
            "route": route,
            "trace": self._trace(state, "grade", f"置信度 {confidence:.2f}，下一步：{route}"),
        }

    def _route(self, state: AgentState) -> str:
        return str(state.get("route") or "clarify")

    def _rewrite(self, state: AgentState) -> dict[str, Any]:
        attempt = int(state.get("attempt") or 0) + 1
        query = self.llm.rewrite_query(state["query"], attempt)
        return {
            "query": query,
            "attempt": attempt,
            "trace": self._trace(state, "rewrite", f"第 {attempt} 次改写：{query}"),
        }

    def _answer(self, state: AgentState) -> dict[str, Any]:
        results = state.get("results") or []
        answer = self.llm.answer(state["original_query"], results, state.get("mode", "qa"))
        citations = [
            {
                "chunk_id": item["id"],
                "score": float(item.get("score", 0.0)),
                "quote": item["content"][:360],
                "filename": item["filename"],
                "knowledge_base_name": item.get("knowledge_base_name", ""),
                "page_number": item.get("page_number"),
                "section_path": item.get("section_path", ""),
                "source_label": item["source_label"],
            }
            for item in results[:5]
        ]
        return {
            "answer": answer,
            "citations": citations,
            "refused": False,
            "trace": self._trace(state, "answer", f"生成完成，附带 {len(citations)} 条引用"),
        }

    def _clarify(self, state: AgentState) -> dict[str, Any]:
        if not state.get("knowledge_base_ids"):
            answer = "当前会话没有挂载知识库。请先选择至少一个知识库，再重新提问。"
        elif not state.get("results"):
            answer = "我在已挂载的知识库中没有找到足够相关的内容。请补充关键词、章节或文件范围。"
        else:
            answer = "现有资料与问题的匹配度不足，我无法给出可靠答案。请缩小问题范围或上传相关资料。"
        return {
            "answer": answer,
            "citations": [],
            "refused": True,
            "trace": self._trace(state, "clarify", "已触发低置信度拒答，避免无依据生成"),
        }

    def _build(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade", self._grade)
        workflow.add_node("rewrite", self._rewrite)
        workflow.add_node("answer", self._answer)
        workflow.add_node("clarify", self._clarify)
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "grade")
        workflow.add_conditional_edges("grade", self._route, {
            "answer": "answer", "rewrite": "rewrite", "clarify": "clarify",
        })
        workflow.add_edge("rewrite", "retrieve")
        workflow.add_edge("answer", END)
        workflow.add_edge("clarify", END)
        return workflow.compile()

    def stream(self, *, query: str, knowledge_base_ids: list[str], mode: str,
               session_id: str | None = None) -> Iterator[dict[str, Any]]:
        if session_id is None:
            session = self.storage.create_session(query[:48] or "新学习会话", knowledge_base_ids)
            session_id = session["id"]
        else:
            session = self.storage.get_session(session_id)
            if not knowledge_base_ids:
                knowledge_base_ids = session["knowledge_base_ids"]
        self.storage.add_message(session_id, "user", query, mode=mode)
        state: AgentState = {
            "original_query": query,
            "query": query,
            "knowledge_base_ids": list(dict.fromkeys(knowledge_base_ids)),
            "mode": mode,
            "attempt": 0,
            "trace": [],
        }
        yield {"event": "started", "session_id": session_id, "mode": mode}
        for update in self.graph.stream(state, stream_mode="updates"):
            for node, values in update.items():
                state.update(values)
                latest = (state.get("trace") or [{}])[-1]
                yield {
                    "event": node,
                    "label": NODE_LABELS.get(node, node),
                    "detail": latest.get("detail", ""),
                    "confidence": state.get("confidence"),
                }
        message = self.storage.add_message(
            session_id, "assistant", state.get("answer", ""), mode=mode,
            confidence=state.get("confidence"), refused=bool(state.get("refused")), trace=state.get("trace"),
        )
        citations = state.get("citations") or []
        if citations:
            self.storage.add_citations(message["id"], citations)
        if self.observability is not None:
            self.observability.record_agent_run(
                session_id=session_id,
                query=query,
                knowledge_base_ids=knowledge_base_ids,
                mode=mode,
                trace=state.get("trace") or [],
                output=state.get("answer", ""),
                confidence=float(state.get("confidence") or 0.0),
                refused=bool(state.get("refused")),
            )
        yield {
            "event": "completed",
            "session_id": session_id,
            "message_id": message["id"],
            "answer": state.get("answer", ""),
            "confidence": state.get("confidence", 0.0),
            "refused": bool(state.get("refused")),
            "citations": citations,
            "trace": state.get("trace") or [],
        }

    def run(self, **kwargs: Any) -> dict[str, Any]:
        final: dict[str, Any] = {}
        for event in self.stream(**kwargs):
            final = event
        return final
