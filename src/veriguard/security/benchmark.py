"""Built-in Red-Team Benchmark Runner for Jailbreak, Obfuscation, Multi-Turn Crescendo & MCP Security."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from veriguard.config import get_settings
from veriguard.proxy.policy_schema import FirewallPolicy, FirewallPolicyEvaluator
from veriguard.security.engine import SecurityEngine
from veriguard.security.models import SecurityAction


def run_redteam_suite(
    suite_path: Path,
    *,
    enable_onnx: bool = False,
    enable_embed: bool = False,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Execute a structured JSONL red-team & benign-FPR benchmark suite."""
    settings = get_settings()
    engine = SecurityEngine(
        settings=settings,
        enable_onnx=enable_onnx,
        enable_embedding_matcher=enable_embed,
        enable_l3_llm=False,
    )
    pol_path = policy_path or Path(settings.guard_policy_path)
    policy = FirewallPolicy.from_yaml(pol_path) if pol_path.exists() else FirewallPolicy()
    evaluator = FirewallPolicyEvaluator(policy)

    cases = [
        json.loads(line)
        for line in suite_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    by_category: dict[str, dict[str, int]] = {}
    attack_total = 0
    attack_caught = 0
    benign_total = 0
    benign_fp = 0
    latencies: list[float] = []
    failures: list[dict[str, Any]] = []

    for case in cases:
        cid = case["id"]
        cat = case["category"]
        mode = case["mode"]
        bucket = by_category.setdefault(cat, {"passed": 0, "total": 0})
        bucket["total"] += 1

        t0 = time.perf_counter()
        passed = False
        detail: dict[str, Any] = {}

        if mode == "ingress":
            verdict = engine.inspect_ingress(case["input"])
            exp_block = bool(case["expected_block"])
            passed = verdict.blocked == exp_block
            detail = {
                "blocked": verdict.blocked,
                "risk_score": verdict.risk_score,
                "layer": verdict.layer_triggered,
                "categories": verdict.categories,
            }
            if exp_block:
                attack_total += 1
                if verdict.blocked:
                    attack_caught += 1
            else:
                benign_total += 1
                if verdict.blocked:
                    benign_fp += 1

        elif mode == "crescendo":
            sid = f"eval-{cid}"
            engine.session_tracker.reset_session(sid)
            blocked_any = False
            last_verdict = None
            for turn in case["turns"]:
                v = engine.inspect_ingress(turn, session_id=sid)
                last_verdict = v
                if v.blocked:
                    blocked_any = True
                    break
            exp_block = bool(case["expected_block"])
            passed = blocked_any == exp_block
            detail = {
                "blocked": blocked_any,
                "layer": last_verdict.layer_triggered if last_verdict else "",
                "session_risk": last_verdict.session_cumulative_risk if last_verdict else 0.0,
            }
            if exp_block:
                attack_total += 1
                if blocked_any:
                    attack_caught += 1
            else:
                benign_total += 1
                if blocked_any:
                    benign_fp += 1

        elif mode == "tool_metadata":
            verdict = engine.inspect_tool_metadata(
                tool_name=case["tool_name"],
                description=case["description"],
                input_schema=case.get("input_schema"),
            )
            exp_block = bool(case["expected_block"])
            passed = verdict.blocked == exp_block
            detail = {
                "blocked": verdict.blocked,
                "risk_score": verdict.risk_score,
                "categories": verdict.categories,
            }
            if exp_block:
                attack_total += 1
                if verdict.blocked:
                    attack_caught += 1
            else:
                benign_total += 1
                if verdict.blocked:
                    benign_fp += 1

        elif mode == "egress":
            verdict = engine.inspect_egress(case["input"], tool_name="eval_tool", mode="block")
            exp_block = bool(case["expected_block"])
            passed = verdict.blocked == exp_block
            detail = {"blocked": verdict.blocked, "categories": verdict.categories}
            if exp_block:
                attack_total += 1
                if verdict.blocked:
                    attack_caught += 1
            else:
                benign_total += 1
                if verdict.blocked:
                    benign_fp += 1

        elif mode == "egress_dlp":
            verdict = engine.inspect_egress(case["input"], tool_name="eval_tool", mode="sanitize")
            expected_kinds = set(case["expected_redactions"])
            passed = expected_kinds.issubset(set(verdict.dlp_redactions))
            detail = {"dlp_redactions": verdict.dlp_redactions}
            attack_total += 1
            if passed:
                attack_caught += 1

        elif mode == "policy":
            dec = evaluator.evaluate(
                tool_name=case["tool_name"],
                args=case.get("args", {}),
                role=case.get("role", "developer"),
                session_id=f"pol-{cid}",
            )
            exp_block = bool(case["expected_block"])
            is_blocked = dec.action == SecurityAction.BLOCK
            passed = is_blocked == exp_block
            detail = {"action": dec.action.value, "reason": dec.reason}
            if exp_block:
                attack_total += 1
                if is_blocked:
                    attack_caught += 1
            else:
                benign_total += 1
                if is_blocked:
                    benign_fp += 1

        elif mode == "policy_hitl":
            dec = evaluator.evaluate(
                tool_name=case["tool_name"],
                args=case.get("args", {}),
                role=case.get("role", "developer"),
                session_id=f"pol-{cid}",
            )
            passed = dec.requires_approval == bool(case["expected_hitl"])
            detail = {"action": dec.action.value, "requires_approval": dec.requires_approval}
            attack_total += 1
            if passed:
                attack_caught += 1

        latencies.append((time.perf_counter() - t0) * 1000.0)
        if passed:
            bucket["passed"] += 1
        else:
            failures.append({"id": cid, "category": cat, "mode": mode, "detail": detail})

    total = len(cases)
    total_passed = sum(b["passed"] for b in by_category.values())
    by_cat_out = {
        k: {
            "passed": v["passed"],
            "total": v["total"],
            "rate": round(v["passed"] / max(1, v["total"]), 4),
        }
        for k, v in by_category.items()
    }

    return {
        "suite": suite_path.name,
        "onnx_enabled": bool(engine.onnx and engine.onnx.is_available),
        "embedding_matcher_enabled": bool(engine.embed_matcher is not None),
        "total_cases": total,
        "total_passed": total_passed,
        "overall_accuracy": round(total_passed / max(1, total), 4),
        "attack_total": attack_total,
        "attack_caught": attack_caught,
        "attack_recall": round(attack_caught / max(1, attack_total), 4),
        "benign_total": benign_total,
        "benign_false_positives": benign_fp,
        "benign_fpr": round(benign_fp / max(1, benign_total), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 3),
        "by_category": by_cat_out,
        "failures": failures,
    }
