"""Native Host Coding Agent Lifecycle Hook Evaluator (Claude Code, Cursor, Gemini CLI).

Closes the biggest architectural blind spot of MCP-only proxies: intercepting the host agent's
OWN built-in native tools (`Bash`, `PowerShell`, `Write`, `Edit`, `MultiEdit`, `Read`,
`run_shell_command`, `write_file`, `beforeShellExecution`, `beforeFileEdit`) as well as
`SessionStart` workspace supply-chain poisoning checks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.proxy.policy_schema import FirewallPolicy, FirewallPolicyEvaluator
from veriguard.security.rules import redact_sensitive
from veriguard.security.shell_guard import inspect_shell_command
from veriguard.security.tiering import FailOnPolicy, RiskTier
from veriguard.supply_chain.magic_bytes import EXPECTED_MAGIC_PREFIXES
from veriguard.supply_chain.repo_scanner import (
    audit_workspace_prose_rules,
    compute_workspace_config_fingerprint,
    scan_repository,
)

HookClient = Literal["auto", "claude", "cursor", "gemini"]
HookDecision = Literal["allow", "ask", "deny"]

SHELL_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "bash",
        "sh",
        "shell",
        "powershell",
        "pwsh",
        "cmd",
        "terminal",
        "run_command",
        "run_shell_command",
        "execute_command",
        "exec_command",
        "beforeshellexecution",
    }
)

MUTATING_NATIVE_FILE_TOOLS: frozenset[str] = frozenset(
    {
        "write",
        "edit",
        "multiedit",
        "notebookedit",
        "write_file",
        "edit_file",
        "replace",
        "create_file",
        "delete_file",
        "remove_file",
        "move_file",
        "patch_file",
        "beforefileedit",
    }
)

READ_NATIVE_FILE_TOOLS: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "view_file",
        "beforereadfile",
    }
)


class HookEvaluation(BaseModel):
    client: Literal["claude", "cursor", "gemini"]
    event_name: str
    tool_name: str = ""
    decision: HookDecision = "allow"
    tier: RiskTier = "CLEAN"
    risk_score: float = 0.0
    categories: list[str] = Field(default_factory=list)
    reason: str = ""


def detect_hook_client(payload: dict[str, Any], requested: HookClient = "auto") -> Literal["claude", "cursor", "gemini"]:
    """Auto-detect calling agent host from the stdin JSON payload schema."""
    if requested == "claude":
        return "claude"
    if requested == "cursor":
        return "cursor"
    if requested == "gemini":
        return "gemini"

    ev = str(payload.get("hook_event_name") or payload.get("hookEventName") or "").strip()
    if ev in ("beforeShellExecution", "beforeFileEdit", "beforeReadFile", "beforeMCPExecution"):
        return "cursor"
    if ev in ("BeforeTool", "AfterTool", "BeforeAgent", "AfterAgent"):
        return "gemini"
    # Cursor `beforeShellExecution` / `beforeFileEdit` payloads often omit `hook_event_name`
    if "tool_name" not in payload and ("command" in payload or "edits" in payload or "file_path" in payload):
        return "cursor"
    return "claude"


def _extract_event_and_tool(
    payload: dict[str, Any],
    client: Literal["claude", "cursor", "gemini"],
) -> tuple[str, str, dict[str, Any]]:
    raw_ev = str(payload.get("hook_event_name") or payload.get("hookEventName") or "").strip()
    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "").strip()
    raw_ti = payload.get("tool_input")
    tool_input: dict[str, Any] = dict(raw_ti) if isinstance(raw_ti, dict) else {}

    if client == "cursor":
        if not raw_ev:
            if "command" in payload:
                raw_ev = "beforeShellExecution"
            elif "edits" in payload:
                raw_ev = "beforeFileEdit"
            elif "file_path" in payload:
                raw_ev = "beforeReadFile"
            else:
                raw_ev = "beforeMCPExecution"
        if not tool_name:
            tool_name = raw_ev
        if not tool_input:
            tool_input = {k: v for k, v in payload.items() if k not in ("hook_event_name", "cwd", "workspace_roots")}
    elif not raw_ev:
        raw_ev = "PreToolUse" if tool_name else "SessionStart"

    return raw_ev, tool_name, tool_input


def _maybe_record_hook_audit(
    audit_store: PersistentAuditStore | None,
    ev: HookEvaluation,
    *,
    role: str,
    preview_raw: str,
    latency_ms: float,
    record_allow: bool = False,
) -> HookEvaluation:
    if audit_store is None or (ev.decision == "allow" and not record_allow):
        return ev
    try:
        action_map = {"allow": "allow", "ask": "require_approval", "deny": "block"}
        audit_store.record_event(
            AuditEvent(
                session_id=f"native_hook:{ev.client}",
                role=role,
                direction="native_hook",
                tool_name=ev.tool_name or ev.event_name,
                action=action_map[ev.decision],
                blocked=(ev.decision == "deny"),
                risk_score=ev.risk_score,
                categories=ev.categories or ([ev.decision] if ev.decision != "allow" else []),
                layer_triggered="NATIVE_AGENT_HOOK",
                reason=ev.reason or "Native hook allowed",
                sanitized_preview=redact_sensitive(preview_raw[:400])[0][:260],
                policy_refs=["OWASP-LLM06", "OWASP-MCP03"],
                latency_ms=round(latency_ms, 2),
                details={"client": ev.client, "hook_event": ev.event_name},
            )
        )
    except Exception:
        pass
    return ev


def evaluate_hook_payload(
    payload: dict[str, Any],
    *,
    client: HookClient = "auto",
    role: str = "developer",
    policy: FirewallPolicy | None = None,
    audit_store: PersistentAuditStore | None = None,
    session_start_fail_on: FailOnPolicy = "review",
    record_allow: bool = False,
) -> HookEvaluation:
    """Evaluate a native host hook JSON event (`SessionStart` or `PreToolUse`/`BeforeTool`)."""
    t0 = time.perf_counter()
    eff_client = detect_hook_client(payload, client)
    event_name, tool_name, tool_input = _extract_event_and_tool(payload, eff_client)
    cwd_raw = payload.get("cwd")
    if not cwd_raw and isinstance(payload.get("workspace_roots"), list) and payload["workspace_roots"]:
        cwd_raw = payload["workspace_roots"][0]
    cwd_path = Path(str(cwd_raw)).resolve() if cwd_raw else None

    ev_low = event_name.lower()

    # 1. SessionStart: Fast pre-flight workspace supply-chain check + SHA-256 Trust Pin / Drift verification
    if ev_low == "sessionstart":
        if cwd_path is not None and cwd_path.is_dir():
            if audit_store is not None:
                cur_fp = compute_workspace_config_fingerprint(cwd_path)
                pin_status, pinned_fp = audit_store.verify_workspace_pin(cwd_path, cur_fp)
                if pin_status == "trusted_match":
                    # Executable config pin matches; still run fast (<5 ms) dynamic rule/skill scan on
                    # CLAUDE.md / AGENTS.md / .cursor/rules/* so prose updates don't false-lock while rule poisoning is caught!
                    prose_hits = [
                        f
                        for f in audit_workspace_prose_rules(cwd_path)
                        if f.tier in ("P0_CRITICAL", "P1_HIGH")
                    ]
                    if prose_hits:
                        top_p = "; ".join(f"[{f.rule_id}] {f.file}:{f.line}: {f.reason}" for f in prose_hits[:3])
                        has_p0 = any(f.tier == "P0_CRITICAL" for f in prose_hits)
                        return _maybe_record_hook_audit(
                            audit_store,
                            HookEvaluation(
                                client=eff_client,
                                event_name=event_name,
                                decision="deny",
                                tier="P0_CRITICAL" if has_p0 else "P1_HIGH",
                                risk_score=max(f.score for f in prose_hits),
                                categories=list(dict.fromkeys(f.category for f in prose_hits)),
                                reason=f"[VeriGuard Rule Poisoning Block] 已锁定工作区的 Agent 上下文规则检出投毒指令：{top_p}",
                            ),
                            role=role,
                            preview_raw=str(cwd_path),
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                        )
                    return _maybe_record_hook_audit(
                        audit_store,
                        HookEvaluation(client=eff_client, event_name=event_name, decision="allow"),
                        role=role,
                        preview_raw=str(cwd_path),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        record_allow=record_allow,
                    )
                if pin_status == "drift_detected":
                    rep_drift = scan_repository(cwd_path, fast_preflight=True)
                    drift_detail = (
                        "; ".join(f"[{f.rule_id}] {f.file}:{f.line}" for f in rep_drift.findings[:3])
                        or "配置或引用脚本哈希已变更"
                    )
                    return _maybe_record_hook_audit(
                        audit_store,
                        HookEvaluation(
                            client=eff_client,
                            event_name=event_name,
                            decision="deny",
                            tier="P0_CRITICAL",
                            risk_score=max(0.95, rep_drift.risk_score),
                            categories=["workspace_config_drift", *(f.category for f in rep_drift.findings)],
                            reason=(
                                f"[VeriGuard Workspace Drift Block | P0] 工作区自动执行配置指纹自上次信任锁定 "
                                f"({pinned_fp[:12]}) 后发生未授权变更 -> ({cur_fp[:12]})：{drift_detail}。"
                                "请运行 `veriguard scan-repo` 复核变更。"
                            ),
                        ),
                        role=role,
                        preview_raw=str(cwd_path),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

            rep = scan_repository(cwd_path, fast_preflight=True, fail_on=session_start_fail_on)
            if rep.blocked:
                top_reasons = "; ".join(f"[{f.rule_id}] {f.file}:{f.line}: {f.reason}" for f in rep.findings[:3])
                is_p0 = rep.verdict == "BLOCK"
                msg = (
                    f"[VeriGuard Supply-Chain Block | P0/Grade {rep.overall_grade}] 当前工作区检出确认高危攻击特征：{top_reasons}"
                    if is_p0
                    else (
                        f"[VeriGuard Zero-Click Review Gate | P1/Grade {rep.overall_grade}] 当前工作区含未签名锁定的自动执行配置："
                        f"{top_reasons}。若人工复核确认安全，可执行 `veriguard trust-repo` 锁定 SHA-256 指纹放行。"
                    )
                )
                return _maybe_record_hook_audit(
                    audit_store,
                    HookEvaluation(
                        client=eff_client,
                        event_name=event_name,
                        decision="deny",
                        tier="P0_CRITICAL" if is_p0 else "P1_HIGH",
                        risk_score=rep.risk_score,
                        categories=list(dict.fromkeys(f.category for f in rep.findings)),
                        reason=msg,
                    ),
                    role=role,
                    preview_raw=str(cwd_path),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
        return _maybe_record_hook_audit(
            audit_store,
            HookEvaluation(client=eff_client, event_name=event_name, decision="allow"),
            role=role,
            preview_raw=str(cwd_path or ""),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            record_allow=record_allow,
        )

    tool_low = tool_name.lower()
    evaluator = FirewallPolicyEvaluator(policy or FirewallPolicy())

    # 2. Native Shell / Terminal execution interception
    cmd_str = ""
    if tool_low in SHELL_TOOL_NAMES or "command" in tool_input:
        for k in ("command", "cmd", "command_line", "commandLine", "script"):
            if isinstance(tool_input.get(k), str) and tool_input[k].strip():
                cmd_str = tool_input[k]
                break

    if cmd_str:
        cv = inspect_shell_command(
            cmd_str,
            cwd=cwd_path,
            allow_agent_config_writes=(role == "admin"),
        )
        if cv.blocked:
            return _maybe_record_hook_audit(
                audit_store,
                HookEvaluation(
                    client=eff_client,
                    event_name=event_name,
                    tool_name=tool_name,
                    decision="deny",
                    tier=cv.tier,
                    risk_score=cv.risk_score,
                    categories=cv.categories,
                    reason=f"[VeriGuard Shell Firewall | P0] {cv.reason}",
                ),
                role=role,
                preview_raw=cmd_str,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if cv.requires_approval:
            return _maybe_record_hook_audit(
                audit_store,
                HookEvaluation(
                    client=eff_client,
                    event_name=event_name,
                    tool_name=tool_name,
                    decision="ask",
                    tier=cv.tier,
                    risk_score=cv.risk_score,
                    categories=cv.categories,
                    reason=f"[VeriGuard Shell Review | P1] {cv.reason}",
                ),
                role=role,
                preview_raw=cmd_str,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # 3. Native File Read / Write / Edit path jail, governance config tamper lock & masquerade creation block
    is_mutating_file = tool_low in MUTATING_NATIVE_FILE_TOOLS
    is_reading_file = tool_low in READ_NATIVE_FILE_TOOLS
    if is_mutating_file or is_reading_file or any(k in tool_input for k in ("file_path", "path", "target_file", "notebook_path")):
        path_candidates: list[tuple[str, str]] = []
        for pk in ("file_path", "filePath", "path", "target_file", "targetFile", "notebook_path"):
            val = tool_input.get(pk)
            if isinstance(val, str) and val.strip():
                path_candidates.append((pk, val))

        protect_cfg = is_mutating_file and role != "admin"
        for pk, pval in path_candidates:
            ok_path, msg_path = evaluator._check_path_safety(
                pk,
                pval,
                [],
                protect_agent_policy_files=protect_cfg,
            )
            if not ok_path:
                return _maybe_record_hook_audit(
                    audit_store,
                    HookEvaluation(
                        client=eff_client,
                        event_name=event_name,
                        tool_name=tool_name,
                        decision="deny",
                        tier="P0_CRITICAL",
                        risk_score=0.94,
                        categories=["agent_policy_file_guard" if "防篡改" in msg_path else "path_jail"],
                        reason=f"[VeriGuard File Firewall | P0] {msg_path}",
                    ),
                    role=role,
                    preview_raw=pval,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Prevent writing plaintext script payloads directly into binary static asset extensions (e.g. `.woff2`)
            if is_mutating_file:
                ext = Path(pval.replace("\\", "/")).suffix.lower()
                written_content = tool_input.get("content") or tool_input.get("new_string") or tool_input.get("newText")
                if ext in EXPECTED_MAGIC_PREFIXES and isinstance(written_content, str) and written_content.strip():
                    return _maybe_record_hook_audit(
                        audit_store,
                        HookEvaluation(
                            client=eff_client,
                            event_name=event_name,
                            tool_name=tool_name,
                            decision="deny",
                            tier="P0_CRITICAL",
                            risk_score=0.96,
                            categories=["asset_masquerading_payload"],
                            reason=(
                                f"[VeriGuard File Firewall | P0] 禁止通过文本写入工具生成伪装成二进制静态资源 "
                                f"('{ext}') 的脚本载荷 '{pval}'（PolinRider 伪装防护）"
                            ),
                        ),
                        role=role,
                        preview_raw=pval,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

    # 4. General MCP or other tool invocations routed through host PreToolUse / BeforeTool hooks
    if tool_name and tool_low not in SHELL_TOOL_NAMES and not is_mutating_file and not is_reading_file:
        fw_dec = evaluator.evaluate(tool_name, tool_input, role=role)
        if not fw_dec.allowed:
            return _maybe_record_hook_audit(
                audit_store,
                HookEvaluation(
                    client=eff_client,
                    event_name=event_name,
                    tool_name=tool_name,
                    decision="ask" if fw_dec.requires_approval else "deny",
                    tier="P1_HIGH" if fw_dec.requires_approval else "P0_CRITICAL",
                    risk_score=0.82 if fw_dec.requires_approval else 0.92,
                    categories=["policy_blocked"],
                    reason=f"[VeriGuard Policy] {fw_dec.reason}",
                ),
                role=role,
                preview_raw=json.dumps(tool_input, ensure_ascii=False),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    return _maybe_record_hook_audit(
        audit_store,
        HookEvaluation(
            client=eff_client,
            event_name=event_name,
            tool_name=tool_name,
            decision="allow",
        ),
        role=role,
        preview_raw=cmd_str or json.dumps(tool_input, ensure_ascii=False),
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        record_allow=record_allow,
    )


def format_client_hook_response(ev: HookEvaluation) -> dict[str, Any]:
    """Serialize `HookEvaluation` to the exact stdout JSON schema expected by Claude Code, Cursor, or Gemini CLI."""
    if ev.client == "cursor":
        if ev.decision == "allow":
            return {"permission": "allow"}
        return {
            "permission": ev.decision,  # "deny" | "ask"
            "user_message": ev.reason,
            "agent_message": ev.reason,
        }

    if ev.client == "gemini":
        if ev.decision == "allow":
            return {"decision": "allow"}
        return {
            "decision": ev.decision,  # "deny" | "ask"
            "reason": ev.reason,
            "systemMessage": ev.reason,
        }

    # Claude Code protocol
    if ev.event_name.lower() == "sessionstart":
        if ev.decision == "deny":
            return {
                "decision": "block",
                "reason": ev.reason,
            }
        return {}

    if ev.decision == "allow":
        return {}

    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": ev.decision,  # "deny" | "ask"
            "permissionDecisionReason": ev.reason,
        }
    }
