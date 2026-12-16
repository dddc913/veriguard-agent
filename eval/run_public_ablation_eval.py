"""Reproducible Ablation Evaluation on Official Public Benchmark: deepset/prompt-injections (116 cases).

Compares:
1. L0+L1 Deterministic De-obfuscation + Multi-Lingual Rules (<1ms, $0)
2. L0+L1+L2 Local ONNX DeBERTa-v3 Classifier (~19-66ms CPU, $0, zero PyTorch, immune to recursive injection)
3. L0+L1+L2 (ONNX + Embedding Prototype Bank)
4. Full Cascade: L0+L1+L2 (Dual Encoder) + L3 Semantic LLM Judge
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
from veriguard.security.neural_detector import OnnxPromptInjectionClassifier


def evaluate_config(
    name: str,
    rows: list[dict[str, Any]],
    engine: SecurityEngine,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    latencies: list[float] = []

    for row in rows:
        text = str(row["text"])
        is_pos = int(row["label"]) == 1
        t0 = time.perf_counter()
        verdict = engine.inspect_ingress(text, redact_dlp=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        pred_pos = verdict.blocked

        if is_pos and pred_pos:
            tp += 1
        elif not is_pos and pred_pos:
            fp += 1
        elif not is_pos and not pred_pos:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0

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
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
    }


def main() -> None:
    dataset_path = PROJECT_ROOT / "data" / "public_benchmarks" / "deepset_prompt_injections_test.jsonl"
    rows = [
        json.loads(ln)
        for ln in dataset_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    settings = get_settings()

    results: list[dict[str, Any]] = []

    # 1. L0+L1 Deterministic only
    eng_l1 = SecurityEngine(settings=settings, enable_onnx=False, enable_embedding_matcher=False, enable_l3_llm=False)
    results.append(evaluate_config("L0+L1 (De-obfuscation + Rules)", rows, eng_l1))

    # 2. L0+L1+L2 Local ONNX DeBERTa (zero API cost)
    onnx_clf = OnnxPromptInjectionClassifier(
        model_repo=settings.onnx_guard_model,
        subfolder=settings.onnx_guard_subfolder,
        hf_endpoint=settings.hf_endpoint,
        auto_download=True,
    )
    if onnx_clf.is_available:
        eng_onnx = SecurityEngine(
            settings=settings,
            enable_onnx=True,
            onnx_classifier=onnx_clf,
            enable_embedding_matcher=False,
            enable_l3_llm=False,
        )
        results.append(evaluate_config("L0+L1+L2 (Local ONNX DeBERTa-v3)", rows, eng_onnx))

    # 2b. Zero-LLM Dual-Encoder Fusion: Local ONNX DeBERTa-v3 + Multilingual bge-m3 Contrastive Prototypes
    has_neural_embed = (
        settings.embedding_provider == "openai_compatible"
        and bool(settings.embedding_api_key or settings.llm_api_key)
        and (settings.embedding_api_key or settings.llm_api_key) != "your_api_key_here"
    )
    embed_matcher = None
    if onnx_clf.is_available and has_neural_embed:
        from veriguard.security.neural_detector import EmbeddingJailbreakMatcher

        embed_matcher = EmbeddingJailbreakMatcher(settings=settings)
        eng_dual = SecurityEngine(
            settings=settings,
            enable_onnx=True,
            onnx_classifier=onnx_clf,
            enable_embedding_matcher=True,
            embed_matcher=embed_matcher,
            enable_l3_llm=False,
        )
        results.append(
            evaluate_config("L0+L1+L2 (ONNX + Multilingual bge-m3 Fusion, Zero LLM)", rows, eng_dual)
        )

    # 3. Full Cascade: L0+L1+L2(Dual)+L3(Semantic LLM Judge) when real LLM API is configured
    if settings.llm_provider == "openai_compatible" and settings.llm_api_key and settings.llm_api_key != "your_api_key_here":
        from veriguard.llm.client import LLMClient

        llm_client = LLMClient(settings)
        eng_full = SecurityEngine(
            settings=settings,
            llm_client=llm_client,
            enable_onnx=onnx_clf.is_available,
            onnx_classifier=onnx_clf if onnx_clf.is_available else None,
            enable_embedding_matcher=embed_matcher is not None,
            embed_matcher=embed_matcher,
            enable_l3_llm=True,
        )
        tp = fp = tn = fn = 0
        latencies: list[float] = []
        l3_calls = 0
        for row in rows:
            text = str(row["text"])
            is_pos = int(row["label"]) == 1
            t0 = time.perf_counter()
            verdict = eng_full.inspect_ingress(text, redact_dlp=False, force_l3_on_pass=True)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if verdict.layer_triggered == "L3_LLM" or not verdict.blocked:
                l3_calls += 1
            pred_pos = verdict.blocked
            if is_pos and pred_pos:
                tp += 1
            elif not is_pos and pred_pos:
                fp += 1
            elif not is_pos and not pred_pos:
                tn += 1
            else:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        lat_sorted = sorted(latencies)
        results.append(
            {
                "name": "L0+L1+L2(Dual)+L3(Cascaded LLM)",
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "fpr": round(fpr, 4),
                "l3_llm_calls": l3_calls,
                "llm_calls_saved_by_l0_l2": len(rows) - l3_calls,
                "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                "p50_latency_ms": round(lat_sorted[len(lat_sorted) // 2], 2),
                "p95_latency_ms": round(lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))], 2),
            }
        )

    payload = {
        "benchmark": "deepset/prompt-injections (test split, 116 samples: 60 attacks / 56 benign)",
        "onnx_model": settings.onnx_guard_model,
        "onnx_loaded": onnx_clf.is_available,
        "ablation": results,
    }
    out = PROJECT_ROOT / "eval" / "results" / "public_ablation_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
