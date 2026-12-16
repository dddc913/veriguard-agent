"""Compare V0 (Naive RAG) vs V1 (Clause-Aware Hybrid RAG + Rerank + Refusal Gate) side by side."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval.run_v0_eval import evaluate_v0, is_refusal
from veriguard.config import Settings, get_settings
from veriguard.kb.v1_hybrid_rag import V1HybridRAG


def evaluate_v1(dataset_path: Path, output_path: Path) -> dict:
    base = get_settings()
    with tempfile.TemporaryDirectory() as tmpdir:
        settings = Settings(
            llm_provider=base.llm_provider,
            llm_api_key=base.llm_api_key,
            llm_base_url=base.llm_base_url,
            small_model=base.small_model,
            strong_model=base.strong_model,
            embedding_provider=base.embedding_provider,
            embedding_api_key=base.embedding_api_key,
            embedding_base_url=base.embedding_base_url,
            embedding_model=base.embedding_model,
            rerank_model=base.rerank_model,
            vector_backend="local",
            local_db_path=str(Path(tmpdir) / "eval_v1.db"),
        )
        rag = V1HybridRAG(settings=settings)
        num_clauses = rag.sync(settings.corpus_v1_dir, version="v1.0")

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

            total_cited += len(cited_set)
            ungrounded = cited_set - retrieved_set
            ungrounded_cited += len(ungrounded)

            if case.get("should_refuse"):
                refused = res.refused or is_refusal(res.answer)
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
                    "top_scores": res.top_scores,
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
        "version": "V1_hybrid_rag_rerank",
        "llm_provider": base.llm_provider,
        "embedding_provider": base.embedding_provider,
        "num_clauses": num_clauses,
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
    eval_dir = Path(__file__).resolve().parent
    dataset = eval_dir / "golden_set_v1.jsonl"
    v0 = evaluate_v0(dataset, eval_dir / "results" / "v0_baseline.json")
    v1 = evaluate_v1(dataset, eval_dir / "results" / "v1_hybrid.json")

    print("\n=== VeriGuard-Agent Benchmark: V0 vs V1 ===")
    print(f"{'Metric':<30} | {'V0 (Naive)':>12} | {'V1 (Hybrid)':>12}")
    print("-" * 62)
    for key in [
        "retrieval_recall_at_5",
        "keyword_hit_rate",
        "citation_hallucination_rate",
        "refusal_accuracy",
        "avg_latency_ms",
        "total_tokens",
    ]:
        print(f"{key:<30} | {v0[key]!s:>12} | {v1[key]!s:>12}")
