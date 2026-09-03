from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.config import Settings
from app.services.embeddings import EmbeddingService
from app.services.indexes import build_index
from app.services.llm import LLMService
from app.services.reranker import CrossEncoderReranker
from app.services.retrieval import HybridRetriever
from app.storage import Storage


def evaluate_cases(storage: Storage, retriever: HybridRetriever, cases: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    all_kb_ids = [item["id"] for item in storage.list_knowledge_bases()]
    details: list[dict[str, Any]] = []
    hits = 0
    reciprocal_rank_sum = 0.0
    for case in cases:
        kb_ids = case.get("knowledge_base_ids") or all_kb_ids
        results = retriever.retrieve(str(case["query"]), kb_ids, fetch_k=max(12, k * 2), final_k=k)
        expected = [str(item).lower() for item in case.get("expected_terms") or []]
        rank = 0
        for index, result in enumerate(results, 1):
            haystack = f"{result.get('content', '')}\n{result.get('parent_content', '')}".lower()
            if expected and any(term in haystack for term in expected):
                rank = index
                break
        hit = rank > 0
        hits += int(hit)
        reciprocal_rank_sum += 1.0 / rank if rank else 0.0
        details.append({"query": case["query"], "hit": hit, "first_relevant_rank": rank or None,
                        "retrieved": [item.get("source_label") for item in results]})
    count = len(cases)
    return {
        "cases": count,
        "k": k,
        "recall_at_k": round(hits / count, 4) if count else 0.0,
        "mrr": round(reciprocal_rank_sum / count, 4) if count else 0.0,
        "details": details,
        "ragas_available": _module_available("ragas"),
        "langfuse_available": _module_available("langfuse"),
    }


def _module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def run_ragas_evaluation(cases: list[dict[str, Any]], retriever: HybridRetriever,
                         llm: LLMService, kb_ids: list[str]) -> dict[str, Any]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    except ImportError:
        return {"status": "unavailable", "detail": "安装 .[eval] 后可运行 Ragas"}
    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for case in cases:
        if not case.get("reference"):
            continue
        results = retriever.retrieve(str(case["query"]), case.get("knowledge_base_ids") or kb_ids)
        rows["question"].append(case["query"])
        rows["answer"].append(llm.answer(case["query"], results, "qa"))
        rows["contexts"].append([item["parent_content"] for item in results])
        rows["ground_truth"].append(case["reference"])
    if not rows["question"]:
        return {"status": "skipped", "detail": "数据集缺少 reference 字段"}
    try:
        result = evaluate(
            Dataset.from_dict(rows),
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        values = result.to_pandas().select_dtypes(include="number").mean().to_dict()
        return {"status": "completed", "scores": {key: round(float(value), 4) for key, value in values.items()}}
    except Exception as exc:
        return {"status": "failed", "detail": str(exc)}


def run_dataset(settings: Settings, dataset_path: str, k: int = 5, run_ragas: bool = False) -> dict[str, Any]:
    path = Path(dataset_path)
    if not path.is_absolute():
        path = settings.base_dir / path
    with path.open("r", encoding="utf-8") as stream:
        cases = json.load(stream)
    storage = Storage(settings.db_path)
    embeddings = EmbeddingService(settings.embed, offline=settings.offline)
    llm = LLMService(settings.chat, offline=settings.offline)
    retriever = HybridRetriever(storage, embeddings, build_index(settings, storage), CrossEncoderReranker(llm))
    result = evaluate_cases(storage, retriever, cases, k)
    if run_ragas:
        result["ragas"] = run_ragas_evaluation(
            cases, retriever, llm, [item["id"] for item in storage.list_knowledge_bases()]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate StudyPilot retrieval")
    parser.add_argument("--dataset", default="evals/golden_cases.json")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--ragas", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_dataset(Settings.load(), args.dataset, args.k, args.ragas), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
