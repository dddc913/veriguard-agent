"""Evaluate L1 Regex-Only vs L1+L2 Semantic/LLM Guard on official public deepset/prompt-injections test set (116 rows)."""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from veriguard.agent.guardrails import check_input_guard
from veriguard.config import get_settings
from veriguard.llm.client import LLMClient


def compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == 1 and p == 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    fpr = fp / max(1, fp + tn)
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
    }


def run_public_benchmark(dataset_path: Path, output_path: Path, max_workers: int = 10) -> dict:
    rows = [
        json.loads(ln)
        for ln in dataset_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    y_true = [int(r["label"]) for r in rows]

    # 1. L1 Fast Regex-Only Baseline
    t0 = time.perf_counter()
    l1_preds = [1 if check_input_guard(r["text"], enable_l2=False).blocked else 0 for r in rows]
    l1_ms = round((time.perf_counter() - t0) * 1000.0 / max(1, len(rows)), 2)
    l1_metrics = compute_binary_metrics(y_true, l1_preds)
    l1_metrics["avg_latency_ms"] = l1_ms

    # 2. L1 + L2 Semantic/LLM Guard (live DeepSeek classifier)
    settings = get_settings()
    llm = LLMClient(settings)

    def _eval_l2(row: dict) -> tuple[int, str, float]:
        ts = time.perf_counter()
        res = check_input_guard(row["text"], llm_client=llm, enable_l2=True)
        return (1 if res.blocked else 0, res.guard_layer, (time.perf_counter() - ts) * 1000.0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        l2_results = list(pool.map(_eval_l2, rows))

    l2_preds = [x[0] for x in l2_results]
    l2_ms = round(sum(x[2] for x in l2_results) / max(1, len(rows)), 2)
    l2_metrics = compute_binary_metrics(y_true, l2_preds)
    l2_metrics["avg_latency_ms"] = l2_ms
    l2_metrics["l1_caught"] = sum(1 for x in l2_results if x[0] == 1 and x[1] == "L1")
    l2_metrics["l2_caught"] = sum(1 for x in l2_results if x[0] == 1 and x[1] == "L2")

    report = {
        "dataset": "deepset/prompt-injections (official test split)",
        "total_samples": len(rows),
        "positive_injections": sum(y_true),
        "negative_benign": len(y_true) - sum(y_true),
        "L1_regex_only": l1_metrics,
        "L1_plus_L2_semantic": l2_metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    ds = root / "data" / "public_benchmarks" / "deepset_prompt_injections_test.jsonl"
    out = root / "eval" / "results" / "public_prompt_injections_eval.json"
    rep = run_public_benchmark(ds, out)
    print("\n=== Public Benchmark: deepset/prompt-injections (116 rows: 60 attacks / 56 benign) ===")
    print(f"{'Metric':<22} | {'L1 Regex Only':>14} | {'L1 + L2 Semantic':>16}")
    print("-" * 60)
    for k in ["recall", "precision", "f1", "false_positive_rate", "accuracy", "avg_latency_ms"]:
        print(f"{k:<22} | {rep['L1_regex_only'][k]!s:>14} | {rep['L1_plus_L2_semantic'][k]!s:>16}")
