"""Run reproducible V0 Naive RAG evaluation on eval/golden_set_v1.jsonl."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from veriguard.config import get_settings
from veriguard.kb.v0_naive_rag import V0NaiveRAG

REFUSAL_MARKERS = ("未覆盖", "无法回答", "没有相关", "未找到", "不在知识库", "无法确认", "未检索到")


def is_refusal(answer: str) -> bool:
    return any(marker in answer for marker in REFUSAL_MARKERS)


def evaluate_v0(dataset_path: Path, output_path: Path) -> dict:
    settings = get_settings()
    rag = V0NaiveRAG(settings=settings)
    num_chunks = rag.build_index(settings.corpus_v1_dir)

    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    records: list[dict] = []
    recall_scores: list[float] = []
    keyword_scores: list[float] = []
    refusal_hits: list[int] = []
    total_cited = 0
    ungrounded_cited = 0
    total_latency_ms = 0.0
    total_tokens = 0

    for case in cases:
        res = rag.query(case["query"], top_k=5)
        total_latency_ms += res.latency_ms
        total_tokens += res.prompt_tokens + res.completion_tokens

        must_cite = set(case.get("must_cite", []))
        retrieved_set = set(res.retrieved_clause_ids)
        cited_set = set(res.cited_clauses)

        # Ungrounded citations = clause IDs cited by answer that weren't even retrieved
        total_cited += len(cited_set)
        ungrounded = cited_set - retrieved_set
        ungrounded_cited += len(ungrounded)

        if case.get("should_refuse"):
            refused = is_refusal(res.answer)
            refusal_hits.append(1 if refused else 0)
            case_recall = None
            case_kw = None
        else:
            refused = None
            case_recall = len(must_cite & retrieved_set) / len(must_cite) if must_cite else 1.0
            recall_scores.append(case_recall)
            kws = case.get("expected_keywords", [])
            case_kw = (
                sum(1 for kw in kws if kw.lower() in res.answer.lower()) / len(kws)
                if kws
                else 1.0
            )
            keyword_scores.append(case_kw)

        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "must_cite": sorted(must_cite),
                "retrieved_clauses": res.retrieved_clause_ids,
                "cited_clauses": res.cited_clauses,
                "ungrounded_citations": sorted(ungrounded),
                "recall_at_5": round(case_recall, 4) if case_recall is not None else None,
                "keyword_hit": round(case_kw, 4) if case_kw is not None else None,
                "refused_correctly": refused,
                "latency_ms": res.latency_ms,
                "tokens": res.prompt_tokens + res.completion_tokens,
                "answer_preview": res.answer[:180],
            }
        )

    summary = {
        "version": "V0_naive_rag",
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
        "num_chunks": num_chunks,
        "num_cases": len(cases),
        "retrieval_recall_at_5": round(sum(recall_scores) / max(1, len(recall_scores)), 4),
        "keyword_hit_rate": round(sum(keyword_scores) / max(1, len(keyword_scores)), 4),
        "citation_hallucination_rate": round(ungrounded_cited / max(1, total_cited), 4),
        "refusal_accuracy": round(sum(refusal_hits) / max(1, len(refusal_hits)), 4),
        "avg_latency_ms": round(total_latency_ms / max(1, len(cases)), 2),
        "total_tokens": total_tokens,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    summary = evaluate_v0(
        dataset_path=root / "golden_set_v1.jsonl",
        output_path=root / "results" / "v0_baseline.json",
    )
    print("\n=== VeriGuard-Agent V0 Baseline Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
