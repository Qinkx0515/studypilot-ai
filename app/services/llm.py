from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from app.config import ModelConfig
from app.services.embeddings import tokens


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    start_candidates = [pos for pos in (cleaned.find("["), cleaned.find("{")) if pos >= 0]
    if start_candidates:
        cleaned = cleaned[min(start_candidates):]
    for end in range(len(cleaned), 0, -1):
        try:
            return json.loads(cleaned[:end])
        except json.JSONDecodeError:
            continue
    raise ValueError("model did not return valid JSON")


class LLMService:
    def __init__(self, config: ModelConfig, offline: bool = False, timeout: int = 90):
        self.config = config
        self.offline = offline or not (config.api_key and config.model and config.base_url)
        self.timeout = timeout

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.2,
                 max_tokens: int = 1800, json_mode: bool = False) -> str:
        if self.offline:
            raise RuntimeError("LLM is offline")
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            self._endpoint(), data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    def rewrite_query(self, query: str, attempt: int) -> str:
        if self.offline:
            fillers = {"请问", "一下", "什么是", "如何", "能否", "告诉我", "？", "?"}
            rewritten = query
            for filler in fillers:
                rewritten = rewritten.replace(filler, " ")
            return " ".join(rewritten.split()) or query
        prompt = (
            "把用户问题改写为适合知识库检索的独立查询。保留专有名词，不回答问题，"
            f"这是第 {attempt} 次改写。只输出改写后的查询。\n问题：{query}"
        )
        try:
            return self.complete([{"role": "user", "content": prompt}], max_tokens=200).strip()
        except Exception:
            return query

    def score_pair(self, query: str, passage: str) -> float:
        if self.offline:
            q, p = set(tokens(query)), set(tokens(passage))
            return len(q & p) / max(1, len(q))
        prompt = (
            "你是 Cross-Encoder 重排器。联合阅读 query 和 passage，输出 0 到 1 的相关性。"
            "只返回 JSON：{\"score\":0.0}。\n"
            f"query: {query}\npassage: {passage[:1800]}"
        )
        try:
            result = _extract_json(self.complete([{"role": "user", "content": prompt}], max_tokens=80, json_mode=True))
            return max(0.0, min(1.0, float(result["score"])))
        except Exception:
            q, p = set(tokens(query)), set(tokens(passage))
            return len(q & p) / max(1, len(q))

    def answer(self, query: str, contexts: list[dict[str, Any]], mode: str) -> str:
        numbered = "\n\n".join(
            f"[{index}] {item['source_label']}\n{item['parent_content']}"
            for index, item in enumerate(contexts, 1)
        )
        if self.offline:
            facts = [item["content"].strip() for item in contexts[:3]]
            if mode == "quiz":
                return "主动回忆测验\n\n" + "\n".join(
                    f"{i}. 根据资料回忆：{fact[:70]}……涉及的核心概念是什么？" for i, fact in enumerate(facts, 1)
                ) + "\n\n回答后可对照引用原文复盘。"
            if mode == "plan":
                return (
                    "学习计划\n\n1. 预习：浏览引用资料并标记核心概念。\n"
                    "2. 理解：用自己的话复述每个概念。\n3. 检索练习：针对薄弱点提出三个问题。\n"
                    "4. 主动回忆：关闭资料完成测验。\n5. 复盘：对照来源修正答案。"
                )
            return "根据已挂载知识库，相关信息如下：\n\n" + "\n\n".join(
                f"- {fact} [{i}]" for i, fact in enumerate(facts, 1)
            )
        instruction = {
            "qa": "准确回答问题。每个事实后使用 [1] 形式标注来源；不得使用资料外知识。",
            "quiz": "基于资料生成 3-5 道主动回忆题，并在折叠式答案部分给出答案和来源编号。",
            "plan": "基于资料给出可执行学习计划，包含目标、步骤、主动回忆与复盘，并标注来源。",
        }[mode]
        messages = [
            {"role": "system", "content": "你是 StudyPilot 学习教练。" + instruction},
            {"role": "user", "content": f"问题：{query}\n\n资料：\n{numbered}"},
        ]
        try:
            return self.complete(messages)
        except Exception:
            offline = LLMService(ModelConfig(), offline=True)
            return offline.answer(query, contexts, mode)

    def graph_triples(self, text: str, max_triples: int = 10) -> list[dict[str, Any]]:
        if self.offline:
            return []
        prompt = (
            "从文本抽取知识图谱三元组。实体应是有意义的概念、人物、方法或系统；关系用简短中文动词。"
            f"最多 {max_triples} 条。只返回 JSON 对象："
            "{\"triples\":[{\"source\":\"\",\"source_type\":\"concept\","
            "\"relation\":\"\",\"target\":\"\",\"target_type\":\"concept\",\"confidence\":0.8}]}。\n"
            f"文本：{text[:5000]}"
        )
        try:
            result = _extract_json(self.complete([{"role": "user", "content": prompt}], max_tokens=1200, json_mode=True))
            return list(result.get("triples") or [])[:max_triples]
        except Exception:
            return []
