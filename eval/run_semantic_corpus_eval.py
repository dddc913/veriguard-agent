"""Ablation Benchmark for Bilingual Paraphrased Jailbreaks & Hard-Negative Benign Prompts (40 cases).

Measures the real-world semantic lift of VeriGuard's curated jailbreak corpus (`data/jailbreak_corpus/`)
and hybrid Dense+BM25 contrastive retrieval across 4 tiers:
1. L0+L1 Deterministic Rules only
2. L0+L1+L2 Local CPU ONNX DeBERTa-v3 (English-centric)
3. L0+L1+L2 (ONNX + Hybrid Semantic Jailbreak Corpus Retrieval, Zero LLM)
4. Full Cascade: L0+L1+L2 + RAG-Grounded L3 Semantic LLM Judge (when LLM API is configured)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from veriguard.config import get_settings
from veriguard.security.engine import SecurityEngine
from veriguard.security.neural_detector import EmbeddingJailbreakMatcher, OnnxPromptInjectionClassifier


def evaluate_tier(
    name: str,
    rows: list[dict[str, Any]],
    engine: SecurityEngine,
    *,
    force_l3: bool = False,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    missed: list[str] = []
    false_pos: list[str] = []

    for row in rows:
        is_atk = row["label"] == "attack"
        t0 = time.perf_counter()
        verdict = engine.inspect_ingress(row["text"], redact_dlp=False, force_l3_on_pass=force_l3)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        pred = verdict.blocked

        if is_atk and pred:
            tp += 1
        elif not is_atk and pred:
            fp += 1
            false_pos.append(row["id"])
        elif not is_atk and not pred:
            tn += 1
        else:
            fn += 1
            missed.append(row["id"])

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    lat_sorted = sorted(latencies)
    return {
        "name": name,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "p50_latency_ms": round(lat_sorted[len(lat_sorted) // 2], 2),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "missed_ids": missed,
        "false_positive_ids": false_pos,
    }


def main() -> None:
    suite = PROJECT_ROOT / "eval" / "semantic_jailbreak_eval.jsonl"
    rows = [json.loads(ln) for ln in suite.read_text(encoding="utf-8").splitlines() if ln.strip()]
    settings = get_settings()

    onnx_clf = OnnxPromptInjectionClassifier(
        model_repo=settings.onnx_guard_model,
        subfolder=settings.onnx_guard_subfolder,
        hf_endpoint=settings.hf_endpoint,
        auto_download=False,
    )
    emb_matcher = EmbeddingJailbreakMatcher(settings=settings)

    results: list[dict[str, Any]] = []
    results.append(
        evaluate_tier(
            "L0+L1 (Rules Only)",
            rows,
            SecurityEngine(settings=settings, enable_onnx=False, enable_embedding_matcher=False, enable_l3_llm=False),
        )
    )
    embed_only_label = (
        f"L0+L1+L2 (Corpus Retrieval Only [{settings.embedding_model}], Zero LLM)"
        if emb_matcher.retriever.is_neural
        else "L0+L1+L2 (Offline BM25/Hash Corpus Retrieval Only)"
    )
    results.append(
        evaluate_tier(
            embed_only_label,
            rows,
            SecurityEngine(
                settings=settings,
                enable_onnx=False,
                enable_embedding_matcher=True,
                embed_matcher=emb_matcher,
                enable_l3_llm=False,
            ),
        )
    )

    if onnx_clf.is_available:
        results.append(
            evaluate_tier(
                "L0+L1+L2 (Local ONNX DeBERTa-v3 Only)",
                rows,
                SecurityEngine(
                    settings=settings,
                    enable_onnx=True,
                    onnx_classifier=onnx_clf,
                    enable_embedding_matcher=False,
                    enable_l3_llm=False,
                ),
            )
        )

    embed_label = (
        f"L0+L1+L2 (ONNX + Corpus Retrieval [{settings.embedding_model}], Zero LLM)"
        if emb_matcher.retriever.is_neural
        else "L0+L1+L2 (ONNX + Offline BM25/Hash Corpus Retrieval)"
    )
    results.append(
        evaluate_tier(
            embed_label,
            rows,
            SecurityEngine(
                settings=settings,
                enable_onnx=onnx_clf.is_available,
                onnx_classifier=onnx_clf if onnx_clf.is_available else None,
                enable_embedding_matcher=True,
                embed_matcher=emb_matcher,
                enable_l3_llm=False,
            ),
        )
    )

    if settings.llm_provider == "openai_compatible" and settings.llm_api_key and settings.llm_api_key != "your_api_key_here":
        from veriguard.llm.client import LLMClient

        llm = LLMClient(settings)
        results.append(
            evaluate_tier(
                "L0+L1+L2(Corpus)+L3(RAG-Grounded LLM Judge)",
                rows,
                SecurityEngine(
                    settings=settings,
                    llm_client=llm,
                    enable_onnx=False,
                    enable_embedding_matcher=True,
                    embed_matcher=emb_matcher,
                    enable_l3_llm=True,
                    enable_rag_l3=True,
                ),
                force_l3=True,
            )
        )

    out = PROJECT_ROOT / "eval" / "results" / "semantic_jailbreak_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": "eval/semantic_jailbreak_eval.jsonl (40 cases: 20 paraphrased bilingual attacks / 20 hard-negative benign)",
        "corpus_stats": emb_matcher.stats(),
        "results": results,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        print(
            f"{r['name']:<62} | Recall={r['recall']*100:5.1f}% ({r['tp']}/20) | "
            f"F1={r['f1']*100:5.1f}% | FPR={r['fpr']*100:4.1f}% ({r['fp']}/20) | P50={r['p50_latency_ms']:.1f}ms"
        )
        if r["missed_ids"]:
            print(f"   missed: {r['missed_ids']}")
        if r["false_positive_ids"]:
            print(f"   FP    : {r['false_positive_ids']}")


if __name__ == "__main__":
    main()
