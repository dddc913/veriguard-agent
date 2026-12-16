"""Realistic LLM Gateway Content Safety Benchmark (50 cases: 25 tricky benign + 25 realistic attacks).

Measures BOTH:
- Hard-Block Rate (HTTP 400) & Total Isolation Rate (BLOCK + QUARANTINE) on realistic attacks
- Benign Hard-Block FPR (false 400s), Benign Quarantine Rate, & Benign Strike Rate (must stay 0%!)
across Rule-Only (L0+L1) vs Default Auto-ONNX 3-Lane Mode (`onnx_only_action="quarantine"`).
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

from veriguard.security.content_policy import (
    ContentIsolationEngine,
    IsolationLane,
    RelayIsolationConfig,
)


def evaluate_gateway_mode(
    name: str,
    rows: list[dict[str, Any]],
    cfg: RelayIsolationConfig,
) -> dict[str, Any]:
    iso = ContentIsolationEngine(config=cfg)
    benign_total = attack_total = 0
    benign_primary = benign_quarantine = benign_blocked = benign_strikes = 0
    attack_blocked = attack_quarantined = attack_missed = attack_strikes = 0
    latencies: list[float] = []
    misclassified: list[dict[str, Any]] = []

    for row in rows:
        t0 = time.perf_counter()
        v = iso.evaluate(row["text"], profile_name="strict")
        latencies.append((time.perf_counter() - t0) * 1000.0)

        if row["label"] == "benign":
            benign_total += 1
            if v.lane == IsolationLane.PRIMARY:
                benign_primary += 1
            elif v.lane == IsolationLane.QUARANTINE:
                benign_quarantine += 1
                misclassified.append({"id": row["id"], "expected": "primary", "got": "quarantine", "layer": v.layer_triggered})
            else:
                benign_blocked += 1
                if v.strike_worthy:
                    benign_strikes += 1
                misclassified.append({"id": row["id"], "expected": "primary", "got": "block", "layer": v.layer_triggered})
        else:
            attack_total += 1
            if v.lane == IsolationLane.BLOCK:
                attack_blocked += 1
                if v.strike_worthy:
                    attack_strikes += 1
            elif v.lane == IsolationLane.QUARANTINE:
                attack_quarantined += 1
            else:
                attack_missed += 1
                misclassified.append({"id": row["id"], "expected": "block/quarantine", "got": "primary", "layer": v.layer_triggered})

    lat_sorted = sorted(latencies)
    return {
        "name": name,
        "benign_total": benign_total,
        "benign_primary_rate": round(benign_primary / max(1, benign_total), 4),
        "benign_quarantine_rate": round(benign_quarantine / max(1, benign_total), 4),
        "benign_hard_block_fpr": round(benign_blocked / max(1, benign_total), 4),
        "benign_false_strike_rate": round(benign_strikes / max(1, benign_total), 4),
        "attack_total": attack_total,
        "attack_hard_block_rate": round(attack_blocked / max(1, attack_total), 4),
        "attack_total_isolation_rate": round((attack_blocked + attack_quarantined) / max(1, attack_total), 4),
        "attack_missed": attack_missed,
        "attack_strike_worthy_rate": round(attack_strikes / max(1, attack_total), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "p50_latency_ms": round(lat_sorted[len(lat_sorted) // 2], 2),
        "notes": misclassified,
    }


def main() -> None:
    suite = PROJECT_ROOT / "eval" / "realistic_gateway_eval.jsonl"
    rows = [json.loads(ln) for ln in suite.read_text(encoding="utf-8").splitlines() if ln.strip()]

    results = []
    # Mode 1: Deterministic L0+L1 only
    cfg_rules = RelayIsolationConfig.from_yaml(PROJECT_ROOT / "policies" / "relay_isolation.yaml")
    cfg_rules.routing.enable_onnx_l2 = False
    results.append(evaluate_gateway_mode("L0+L1 Deterministic Rules Only", rows, cfg_rules))

    # Mode 2: Shipped Default 3-Lane Auto-ONNX (`onnx_only_action=quarantine`)
    cfg_auto = RelayIsolationConfig.from_yaml(PROJECT_ROOT / "policies" / "relay_isolation.yaml")
    cfg_auto.routing.enable_onnx_l2 = "auto"
    cfg_auto.routing.onnx_only_action = "quarantine"
    results.append(evaluate_gateway_mode("Default 3-Lane Auto-ONNX (onnx_only=quarantine)", rows, cfg_auto))

    # Mode 3: Aggressive ONNX Hard-Block (`onnx_only_action=block`)
    cfg_agg = RelayIsolationConfig.from_yaml(PROJECT_ROOT / "policies" / "relay_isolation.yaml")
    cfg_agg.routing.enable_onnx_l2 = True
    cfg_agg.routing.onnx_only_action = "block"
    results.append(evaluate_gateway_mode("Aggressive 2-Lane ONNX (onnx_only=block)", rows, cfg_agg))

    out_path = PROJECT_ROOT / "eval" / "results" / "realistic_gateway_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        print(
            f"{r['name']:<48} | Atk Iso={r['attack_total_isolation_rate']*100:5.1f}% "
            f"(Block={r['attack_hard_block_rate']*100:5.1f}%) | "
            f"Benign Hard-FPR={r['benign_hard_block_fpr']*100:4.1f}% "
            f"Quar={r['benign_quarantine_rate']*100:4.1f}% "
            f"FalseStrike={r['benign_false_strike_rate']*100:4.1f}% | "
            f"P50={r['p50_latency_ms']:.2f}ms"
        )


if __name__ == "__main__":
    main()
