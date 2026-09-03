from __future__ import annotations

import re
from collections import Counter
from typing import Any

from app.services.embeddings import tokens
from app.services.llm import LLMService
from app.storage import Storage


STOP = {"这个", "那个", "我们", "你们", "他们", "以及", "进行", "可以", "通过", "使用", "支持", "一个", "一种"}


def _fallback_triples(parent: dict[str, Any], limit: int = 8) -> list[dict[str, Any]]:
    text = parent["content"]
    candidates = [token for token in tokens(text) if len(token) >= 2 and token not in STOP]
    keywords = [term for term, _ in Counter(candidates).most_common(6)]
    if not keywords:
        latin = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text)
        keywords = [term for term, _ in Counter(latin).most_common(6)]
    anchor = parent.get("section_path") or (keywords[0] if keywords else "文档知识")
    triples = []
    for keyword in keywords:
        if keyword == anchor:
            continue
        triples.append({
            "source": anchor[:80], "source_type": "section",
            "relation": "包含概念", "target": keyword[:80], "target_type": "concept", "confidence": 0.55,
        })
    return triples[:limit]


class KnowledgeGraphService:
    def __init__(self, storage: Storage, llm: LLMService):
        self.storage = storage
        self.llm = llm

    def build_for_document(self, document_id: str, parents: list[dict[str, Any]]) -> int:
        triples: list[dict[str, Any]] = []
        for parent in parents:
            extracted = self.llm.graph_triples(parent["content"]) or _fallback_triples(parent)
            for triple in extracted:
                source = str(triple.get("source") or "").strip()
                target = str(triple.get("target") or "").strip()
                relation = str(triple.get("relation") or "相关").strip()
                if not source or not target or source == target:
                    continue
                triples.append({
                    **triple,
                    "source": source[:120], "target": target[:120], "relation": relation[:80],
                    "knowledge_base_id": parent["knowledge_base_id"],
                    "source_chunk_id": parent["id"],
                })
        self.storage.replace_document_graph(document_id, triples)
        return len(triples)
