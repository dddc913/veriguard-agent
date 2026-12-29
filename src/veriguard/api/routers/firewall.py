"""Routes for Guard Playground, MCP Firewall Simulator, Scanner, Audit, HITL & Policy APIs."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from veriguard.api.schemas import (
    GuardInspectRequest,
    HITLCreateRequest,
    HITLDecisionRequest,
    PolicyCompileRequest,
    PolicyUpdateRequest,
    ProxySimulateRequest,
    SandboxExecApiRequest,
    ShellCheckRequest,
    SupplyChainScanRequest,
    ToolScanRequest,
    WorkspacePinRequest,
)
from veriguard.api.state import AppContext
from veriguard.kb.parser import parse_markdown_clauses
from veriguard.kb.policy_compiler import compile_policy_from_clauses, compile_policy_from_path
from veriguard.observability.audit_store import AuditEvent
from veriguard.proxy.mcp_proxy import _replace_strings, audit_upstream_stdio_server
from veriguard.proxy.policy_schema import FirewallPolicy
from veriguard.proxy.tool_scanner import scan_server_tools
from veriguard.security.rules import redact_sensitive


def build_firewall_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(dependencies=[Depends(ctx.require_admin)])

    # --- Guard Playground ---
    @router.post("/api/v1/guard/inspect")
    def guard_inspect(req: GuardInspectRequest) -> dict[str, Any]:
        eng = ctx.get_security_engine(
            enable_onnx=req.enable_onnx,
            enable_embed=req.enable_embed,
            enable_l3=req.enable_l3,
        )
        verdict = (
            eng.inspect_egress(req.text, tool_name="playground_egress", mode=req.egress_mode)
            if req.direction == "egress"
            else eng.inspect_ingress(req.text, session_id=req.session_id)
        )
        if req.record_audit:
            ctx.get_audit_store().record_event(
                AuditEvent(
                    session_id=req.session_id or "playground",
                    role="playground",
                    direction=req.direction,
                    tool_name="guard_playground",
                    action=verdict.action.value,
                    blocked=verdict.blocked,
                    risk_score=verdict.risk_score,
                    categories=verdict.categories,
                    layer_triggered=verdict.layer_triggered,
                    reason=verdict.reason,
                    sanitized_preview=verdict.sanitized_text[:280],
                    policy_refs=verdict.policy_refs,
                    latency_ms=verdict.latency_ms,
                    details={
                        "obfuscation_flags": verdict.obfuscation_flags,
                        "decoded_payloads": verdict.decoded_payloads,
                        "dlp_redactions": verdict.dlp_redactions,
                    },
                )
            )
        return verdict.model_dump()

    @router.post("/api/v1/guard/session/reset")
    def reset_guard_session(session_id: str = "crescendo-demo") -> dict[str, Any]:
        ctx.get_security_engine().session_tracker.reset_session(session_id)
        return {"status": "reset", "session_id": session_id}

    # --- MCP Proxy Simulator & Tool Poisoning Scanner ---
    @router.post("/api/v1/proxy/simulate")
    async def proxy_simulate(req: ProxySimulateRequest) -> dict[str, Any]:
        from mcp import types

        fw = ctx.get_firewall()
        db_poisoned, db_rug_pull = await asyncio.to_thread(
            fw.audit_store.get_tool_security_flags, fw.server_id, req.tool_name
        )
        if (db_poisoned and fw.policy.security.block_tool_poisoning) or (
            db_rug_pull and fw.policy.security.block_rug_pull
        ):
            reason = f"工具 '{req.tool_name}' 已被 Tool Poisoning / Rug-Pull 策略阻断"
            layer = "TOOL_SCANNER" if db_poisoned else "FINGERPRINT_LOCK"
            await asyncio.to_thread(
                fw.audit_store.record_event,
                AuditEvent(
                    session_id=req.session_id,
                    role=req.role,
                    direction="ingress",
                    tool_name=req.tool_name,
                    action="block",
                    blocked=True,
                    risk_score=0.95,
                    categories=["tool_poisoning" if db_poisoned else "rug_pull_changed"],
                    layer_triggered=layer,
                    reason=reason,
                    policy_refs=["OWASP-MCP03"],
                ),
            )
            return {"status": "blocked", "layer": layer, "reason": reason}

        if fw.policy._resolve_action(req.tool_name, req.role)[0] == "require_approval":
            redact_ing = fw.policy.should_redact_ingress_dlp(req.tool_name)
            ing = await asyncio.to_thread(
                fw.security.inspect_ingress,
                json.dumps(req.arguments, ensure_ascii=False),
                session_id=req.session_id,
                redact_dlp=redact_ing,
            )
            if ing.blocked:
                await asyncio.to_thread(
                    fw.audit_store.record_event,
                    AuditEvent(
                        session_id=req.session_id,
                        role=req.role,
                        direction="ingress",
                        tool_name=req.tool_name,
                        action="block",
                        blocked=True,
                        risk_score=ing.risk_score,
                        categories=ing.categories,
                        layer_triggered=ing.layer_triggered,
                        reason=ing.reason,
                        policy_refs=ing.policy_refs or ["OWASP-LLM01"],
                    ),
                )
                return {"status": "blocked", "layer": ing.layer_triggered, "verdict": ing.model_dump()}
            sanitized_sim_args = (
                _replace_strings(req.arguments, lambda s: redact_sensitive(s)[0])
                if redact_ing
                else dict(req.arguments)
            )
            policy_dec = await asyncio.to_thread(
                fw.evaluator.evaluate,
                tool_name=req.tool_name,
                args=sanitized_sim_args,
                role=req.role,
                session_id=req.session_id,
            )
            if not policy_dec.allowed and not policy_dec.requires_approval:
                await asyncio.to_thread(
                    fw.audit_store.record_event,
                    AuditEvent(
                        session_id=req.session_id,
                        role=req.role,
                        direction="ingress",
                        tool_name=req.tool_name,
                        action="block",
                        blocked=True,
                        risk_score=0.90,
                        categories=[policy_dec.matched_rule or "policy_denied"],
                        layer_triggered="POLICY_ENGINE",
                        reason=policy_dec.reason,
                        policy_refs=policy_dec.policy_refs,
                    ),
                )
                return {
                    "status": "blocked",
                    "layer": "POLICY_ENGINE",
                    "reason": policy_dec.reason,
                    "policy_refs": policy_dec.policy_refs,
                }
            if policy_dec.requires_approval:
                apr_id = await asyncio.to_thread(
                    ctx.get_hitl().submit_request,
                    session_id=req.session_id,
                    role=req.role,
                    tool_name=req.tool_name,
                    sanitized_args=policy_dec.sanitized_args,
                    reason=policy_dec.reason,
                    policy_refs=policy_dec.policy_refs,
                )
                return {
                    "status": "pending_approval",
                    "approval_id": apr_id,
                    "reason": policy_dec.reason,
                    "policy_refs": policy_dec.policy_refs,
                }

        async def _mock_upstream(name: str, s_args: dict[str, Any]) -> types.CallToolResult:
            out_txt = req.mock_upstream_output or (
                f"[Upstream MCP '{name}' executed cleanly] args={json.dumps(s_args, ensure_ascii=False)}"
            )
            return types.CallToolResult(content=[types.TextContent(type="text", text=out_txt)])

        res = await fw.intercept_tool_call(
            tool_name=req.tool_name,
            arguments=req.arguments,
            upstream_caller=_mock_upstream,
            role=req.role,
            session_id=req.session_id,
        )
        texts = [getattr(c, "text", "") for c in res.content]
        return {
            "status": "blocked" if res.is_error else "allowed",
            "is_error": res.is_error,
            "content": texts,
        }

    @router.post("/api/v1/scanner/scan-tools")
    async def scan_tools_api(req: ToolScanRequest) -> dict[str, Any]:
        store = ctx.get_audit_store()
        sec = ctx.get_security_engine()
        if req.mode == "custom":
            rep = await asyncio.to_thread(
                scan_server_tools,
                server_id=req.server_id,
                tools=req.tools,
                security_engine=sec,
                audit_store=store,
            )
            return rep.model_dump()

        cmd = [sys.executable, "-m", "veriguard.proxy.demo_vuln_server"]
        if req.mode == "demo_poison":
            cmd.append("--poison")
        elif req.mode == "demo_rug_pull":
            # Ensure a clean baseline fingerprint exists so clicking "模拟 Rug-Pull 篡改"
            # directly on a fresh DB still demonstrates SHA-256 drift detection instead of
            # silently pinning the mutated description as the initial baseline.
            existing = await asyncio.to_thread(store.list_fingerprints, req.server_id)
            if not existing:
                await audit_upstream_stdio_server(
                    list(cmd),
                    db_path=ctx.cfg.local_db_path,
                    server_id=req.server_id,
                    enable_onnx=ctx.cfg.enable_onnx_guard,
                )
            cmd.append("--rug-pull")
        rep = await audit_upstream_stdio_server(
            cmd,
            db_path=ctx.cfg.local_db_path,
            server_id=req.server_id,
            enable_onnx=ctx.cfg.enable_onnx_guard,
        )
        return rep.model_dump()

    # --- Persistent Audit & SSE ---
    @router.get("/api/v1/firewall/audit/stats")
    def firewall_stats() -> dict[str, Any]:
        return ctx.get_audit_store().get_stats()

    @router.get("/api/v1/firewall/audit/events")
    def firewall_events(limit: int = 50, blocked_only: bool = False) -> dict[str, Any]:
        events = ctx.get_audit_store().list_events(limit=limit, blocked_only=blocked_only)
        return {"count": len(events), "events": events}

    @router.get("/api/v1/firewall/audit/stream")
    async def firewall_audit_stream(request: Request) -> StreamingResponse:
        store = ctx.get_audit_store()

        async def _gen() -> AsyncIterator[str]:
            last_id = ""
            for _ in range(30):
                if await request.is_disconnected():
                    break
                events = await asyncio.to_thread(store.list_events, 10)
                stats = await asyncio.to_thread(store.get_stats)
                top_id = events[0]["event_id"] if events else ""
                if top_id != last_id or last_id == "":
                    last_id = top_id
                    payload = {"stats": stats, "events": events}
                    yield f"event: audit_snapshot\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                await asyncio.sleep(2.0)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    # --- HITL Approval Queue ---
    @router.get("/api/v1/hitl/approvals")
    def list_hitl(status: str | None = None, limit: int = 50) -> dict[str, Any]:
        items = ctx.get_audit_store().list_approvals(status=status, limit=limit)
        return {"count": len(items), "approvals": items}

    @router.post("/api/v1/hitl/approvals")
    def create_hitl(req: HITLCreateRequest) -> dict[str, Any]:
        apr_id = ctx.get_hitl().submit_request(
            session_id=req.session_id,
            role=req.role,
            tool_name=req.tool_name,
            sanitized_args=req.sanitized_args,
            reason=req.reason,
            policy_refs=req.policy_refs,
        )
        return {"approval_id": apr_id, "status": "pending"}

    @router.post("/api/v1/hitl/approvals/{approval_id}/decide")
    def decide_hitl(approval_id: str, req: HITLDecisionRequest) -> dict[str, Any]:
        ok = ctx.get_hitl().decide(approval_id, approve=req.approve, reviewer_note=req.reviewer_note)
        if not ok:
            raise HTTPException(status_code=404, detail="审批单不存在或已被处理")
        rec = ctx.get_audit_store().get_approval(approval_id)
        ctx.get_audit_store().record_event(
            AuditEvent(
                session_id=rec["session_id"] if rec else "hitl",
                role=rec["role"] if rec else "reviewer",
                direction="hitl",
                tool_name=rec["tool_name"] if rec else "",
                action="allow" if req.approve else "block",
                blocked=not req.approve,
                risk_score=0.2 if req.approve else 0.85,
                categories=["hitl_approved" if req.approve else "hitl_rejected"],
                layer_triggered="HITL_REVIEWER",
                reason=f"人工审批{'通过' if req.approve else '拒绝'} ({approval_id})：{req.reviewer_note or '无备注'}",
                policy_refs=rec["policy_refs"] if rec else [],
            )
        )
        return {"approval_id": approval_id, "status": "approved" if req.approve else "rejected"}

    # --- MCP Policy YAML & Policy-to-Guardrail Compiler ---
    @router.get("/api/v1/policy/current")
    def get_current_policy() -> dict[str, Any]:
        pol = ctx.get_policy()
        return {"policy": pol.model_dump(), "yaml": pol.to_yaml_str()}

    @router.put("/api/v1/policy/current")
    def update_current_policy(req: PolicyUpdateRequest) -> dict[str, Any]:
        try:
            new_pol = FirewallPolicy.from_yaml_str(req.yaml_text)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"YAML 策略校验失败：{exc}") from exc
        ctx.set_policy(new_pol)
        return {"status": "updated", "policy": new_pol.model_dump(), "yaml": new_pol.to_yaml_str()}

    @router.post("/api/v1/policy/compile")
    def compile_policy_api(req: PolicyCompileRequest) -> dict[str, Any]:
        if req.source == "custom":
            if not (req.markdown_text and req.markdown_text.strip()):
                raise HTTPException(
                    status_code=422,
                    detail="source='custom' requires non-empty markdown_text.",
                )
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".md", encoding="utf-8", delete=False
            ) as tmp:
                tmp.write(req.markdown_text)
                tmp_path = Path(tmp.name)
            try:
                clauses = parse_markdown_clauses(tmp_path)
                rep = compile_policy_from_clauses(
                    clauses, source_label="custom_uploaded.md", policy_name=req.policy_name
                )
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            target = ctx.cfg.corpus_v1_dir if req.source == "corpus_v1" else ctx.cfg.corpus_v2_dir
            rep = compile_policy_from_path(target, policy_name=req.policy_name)

        return {
            "source": rep.source,
            "clauses_scanned": rep.clauses_scanned,
            "matched_control_clauses": rep.matched_control_clauses,
            "warnings": rep.warnings,
            "yaml": rep.policy.to_yaml_str(),
            "policy": rep.policy.model_dump(),
        }

    # --- Supply-Chain Scanner, Shell Command AST & Workstation Host Audit APIs ---
    @router.post("/api/v1/supply-chain/check-cmd")
    def check_command_api(req: ShellCheckRequest) -> dict[str, Any]:
        from veriguard.security.shell_guard import inspect_shell_command

        cwd_p = Path(req.cwd) if req.cwd and Path(req.cwd).is_dir() else None
        verdict = inspect_shell_command(req.command, cwd=cwd_p)
        if req.record_audit and (verdict.blocked or verdict.requires_approval):
            ctx.get_audit_store().record_event(
                AuditEvent(
                    session_id="api_shell_guard",
                    role="admin_api",
                    direction="ingress",
                    tool_name="shell_command_guard",
                    action=verdict.action,
                    blocked=verdict.blocked,
                    risk_score=verdict.risk_score,
                    categories=verdict.categories,
                    layer_triggered="SHELL_COMMAND_GUARD",
                    reason=verdict.reason,
                    sanitized_preview=redact_sensitive(req.command[:300])[0],
                    policy_refs=verdict.policy_refs,
                )
            )
        return verdict.model_dump()

    @router.post("/api/v1/supply-chain/scan-repo")
    async def scan_repo_api(req: SupplyChainScanRequest) -> dict[str, Any]:
        from veriguard.supply_chain import scan_repository, to_sarif_report

        p = Path(req.target_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Target path not found: {req.target_path}")
        rep = await asyncio.to_thread(scan_repository, p, fast_preflight=req.fast_preflight, fail_on=req.fail_on)
        if req.output_format == "sarif":
            return to_sarif_report(rep)
        return rep.model_dump()

    @router.post("/api/v1/supply-chain/scan-skill")
    async def scan_skill_api(req: SupplyChainScanRequest) -> dict[str, Any]:
        from veriguard.supply_chain import scan_skill_bundle, to_sarif_report

        p = Path(req.target_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Target skill path not found: {req.target_path}")
        rep = await asyncio.to_thread(scan_skill_bundle, p, fail_on=req.fail_on)
        if req.output_format == "sarif":
            return to_sarif_report(rep)
        return rep.model_dump()

    @router.get("/api/v1/supply-chain/scan-host")
    async def scan_host_api() -> dict[str, Any]:
        from veriguard.supply_chain import scan_local_agent_host

        rep = await asyncio.to_thread(scan_local_agent_host)
        return rep.model_dump()

    @router.get("/api/v1/supply-chain/pins")
    def list_workspace_pins_api() -> dict[str, Any]:
        pins = ctx.get_audit_store().list_workspace_pins()
        return {"count": len(pins), "pins": pins}

    @router.post("/api/v1/supply-chain/pins")
    async def mutate_workspace_pin_api(req: WorkspacePinRequest) -> dict[str, Any]:
        from veriguard.supply_chain import scan_repository

        p = Path(req.workspace_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Workspace path not found: {req.workspace_path}")
        store = ctx.get_audit_store()
        if req.action == "revoke":
            removed = await asyncio.to_thread(store.unpin_workspace, p)
            return {"status": "revoked" if removed else "not_found", "workspace_path": str(p.resolve())}

        rep = await asyncio.to_thread(scan_repository, p, fast_preflight=True)
        has_critical = any(f.severity == "CRITICAL" for f in rep.findings)
        if has_critical and not req.force:
            raise HTTPException(
                status_code=409,
                detail=f"工作区存在 CRITICAL 供应链风险（grade={rep.overall_grade}），拒绝锁定信任指纹（需先清理或显式传 force=true）",
            )
        pin = await asyncio.to_thread(store.pin_workspace, p, rep.config_fingerprint, note=req.note)
        return {"status": "pinned", "pin": pin, "grade": rep.overall_grade}

    @router.post("/api/v1/supply-chain/sandbox-exec")
    async def sandbox_exec_api(req: SandboxExecApiRequest) -> dict[str, Any]:
        import shutil

        from veriguard.security.sandbox_exec import run_sandboxed_command

        if not ctx.cfg.allow_api_sandbox_exec:
            raise HTTPException(status_code=403, detail="API sandbox execution disabled via ALLOW_API_SANDBOX_EXEC=false")

        if req.runtime == "python":
            argv: list[str] | str = [sys.executable, "-c", req.code_or_command]
        elif req.runtime == "node":
            node_bin = shutil.which("node")
            if not node_bin:
                raise HTTPException(status_code=503, detail="Node.js runtime not found on server PATH")
            argv = [node_bin, "-e", req.code_or_command]
        else:
            argv = req.code_or_command

        with tempfile.TemporaryDirectory(prefix="vg_api_sbx_cwd_") as empty_cwd:
            res = await asyncio.to_thread(
                run_sandboxed_command,
                argv,
                cwd=Path(empty_cwd),
                no_network=req.no_network,
                allow_loopback=req.allow_loopback,
                isolate_home=req.isolate_home,
                protect_host_home=True,
                scrub_env=True,
                skip_static_check=req.skip_static_check,
                allow_degraded=req.allow_degraded,
                timeout_seconds=min(10.0, req.timeout_seconds),
            )

        blocked_flag = res.blocked_pre_exec or res.runtime_violation_detected or res.timed_out
        ctx.get_audit_store().record_event(
            AuditEvent(
                session_id="api_sandbox",
                role="admin_api",
                direction="sandbox_exec",
                tool_name=f"sandbox:{req.runtime}",
                action="block" if blocked_flag else "allow",
                blocked=blocked_flag,
                risk_score=0.95 if blocked_flag else 0.0,
                categories=(
                    ["pre_exec_blocked"]
                    if res.blocked_pre_exec
                    else (["runtime_sandbox_violation"] if res.runtime_violation_detected else (["timeout"] if res.timed_out else []))
                ),
                layer_triggered="SANDBOX_EXEC",
                reason=res.reason,
                sanitized_preview=redact_sensitive(req.code_or_command[:260])[0],
                policy_refs=["OWASP-LLM06"],
                latency_ms=res.duration_ms,
                details={"active_isolations": res.active_isolations, "dropped_artifacts": res.dropped_home_artifacts},
            )
        )
        return res.model_dump()

    return router
