"""Protocol-Level Transparent Zero-Trust MCP Security Proxy (stdio & Streamable HTTP).

Sits transparently between any MCP Client (Claude Desktop, Cursor, Windsurf, LangGraph) and
any upstream MCP Server (Postgres, Filesystem, GitHub, Slack, or built-in demo target):
- tools/list interception: Tool Poisoning scan, SHA-256 Rug-Pull fingerprint lock, RBAC hiding
- tools/call ingress: 4-tier Jailbreak/Injection/DLP guard + YAML Policy (RBAC, Path Jail, SQL AST, Rate Limit) + HITL approval
- tools/call & resources/read egress: Indirect Prompt Injection quarantine/blocking + Secret/PII leak redaction
- Persistent SQLite audit trail + SQLite-backed Multi-Turn Crescendo session tracking
- Supports BOTH `stdio` (Claude Desktop / Cursor) and `Streamable HTTP` (`/mcp` microservice gateway)
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
import time
import warnings
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from veriguard.config import Settings, get_settings
from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.proxy.hitl import HITLApprovalBroker
from veriguard.proxy.policy_schema import FirewallPolicy, FirewallPolicyEvaluator
from veriguard.proxy.tool_scanner import ServerAuditReport, scan_server_tools, scan_tool_definition
from veriguard.security.engine import SecurityEngine
from veriguard.security.models import SecurityAction
from veriguard.security.rules import redact_sensitive, sanitize_egress_injections

UPSTREAM_MCP_TIMEOUT_SECONDS = 30.0


def _isolate_stdio_logging() -> None:
    """Guarantee zero stray log/warning bytes touch stdout during MCP stdio JSON-RPC transport."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    warnings.filterwarnings("ignore")


def _walk_strings(value: Any, path: str = "") -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if isinstance(value, str):
        items.append((path or "arg", value))
    elif isinstance(value, dict):
        for k, v in value.items():
            sub = f"{path}.{k}" if path else str(k)
            items.extend(_walk_strings(v, sub))
    elif isinstance(value, list):
        for idx, v in enumerate(value):
            items.extend(_walk_strings(v, f"{path}[{idx}]"))
    return items


def _replace_strings(value: Any, transform: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, dict):
        return {k: _replace_strings(v, transform) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_strings(v, transform) for v in value]
    return value


def _blocked_tool_result(
    reason: str,
    *,
    category: str = "policy_blocked",
    policy_refs: list[str] | None = None,
    layer: str = "POLICY",
) -> types.CallToolResult:
    payload = {
        "veriguard_blocked": True,
        "layer": layer,
        "category": category,
        "reason": reason,
        "policy_refs": policy_refs or [],
    }
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))],
        is_error=True,
    )


class VeriGuardMCPFirewall:
    """Core Zero-Trust MCP Firewall orchestrating tools/list, tools/call & resources/read interception."""

    def __init__(
        self,
        policy: FirewallPolicy | None = None,
        *,
        settings: Settings | None = None,
        security_engine: SecurityEngine | None = None,
        audit_store: PersistentAuditStore | None = None,
        hitl_broker: HITLApprovalBroker | None = None,
        role: str = "developer",
        server_id: str = "upstream-mcp",
        auto_approve_hitl: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if policy is None:
            default_path = Path(self.settings.guard_policy_path)
            self.policy = (
                FirewallPolicy.from_yaml(default_path)
                if default_path.exists()
                else FirewallPolicy()
            )
        else:
            self.policy = policy

        self.evaluator = FirewallPolicyEvaluator(self.policy)
        self.audit_store = audit_store or PersistentAuditStore(self.settings.local_db_path)
        eff_l3 = self.policy.security.enable_l3_llm or self.settings.enable_l2_guard
        l3_llm = None
        if (
            eff_l3
            and self.settings.llm_provider == "openai_compatible"
            and self.settings.llm_api_key
            and self.settings.llm_api_key != "your_api_key_here"
        ):
            from veriguard.llm.client import LLMClient

            l3_llm = LLMClient(self.settings)

        self.security = security_engine or SecurityEngine(
            settings=self.settings,
            llm_client=l3_llm,
            enable_onnx=self.policy.security.enable_l2_onnx or self.settings.enable_onnx_guard,
            enable_embedding_matcher=self.policy.security.enable_l2_embedding
            or self.settings.enable_embedding_jailbreak_matcher,
            enable_l3_llm=eff_l3,
            block_threshold=self.policy.security.block_threshold,
            session_db_path=str(self.audit_store.db_path),
        )
        self.hitl = hitl_broker or HITLApprovalBroker(
            self.audit_store,
            timeout_seconds=self.settings.hitl_timeout_seconds,
        )
        self.role = role
        self.server_id = server_id
        self.auto_approve_hitl = auto_approve_hitl
        self._poisoned_tools: set[str] = set()
        self._rug_pull_tools: set[str] = set()
        self._audited_servers: set[str] = set()
        self._audit_lock = asyncio.Lock()

    async def ensure_tools_audited(
        self,
        upstream_session: ClientSession,
        *,
        role: str | None = None,
        server_id: str | None = None,
    ) -> None:
        """Single-flight cold-start tools/list audit preventing direct tools/call poisoning or Rug-Pull bypasses."""
        eff_server = server_id or self.server_id
        if eff_server in self._audited_servers:
            return
        async with self._audit_lock:
            if eff_server in self._audited_servers:
                return
            upstream_res = await asyncio.wait_for(
                upstream_session.list_tools(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS
            )
            self.filter_and_audit_tools(
                list(upstream_res.tools),
                role=role,
                server_id=eff_server,
            )
            self._audited_servers.add(eff_server)

    def filter_and_audit_tools(
        self,
        upstream_tools: list[types.Tool],
        *,
        role: str | None = None,
        server_id: str | None = None,
    ) -> tuple[list[types.Tool], list[dict[str, Any]]]:
        """Inspect upstream tools/list for Tool Poisoning, Rug-Pull mutations, and RBAC visibility."""
        eff_role = role or self.role
        eff_server = server_id or self.server_id
        safe_tools: list[types.Tool] = []
        blocked_reports: list[dict[str, Any]] = []

        for tool in upstream_tools:
            t0 = time.perf_counter()
            schema = tool.input_schema if isinstance(tool.input_schema, dict) else {}
            ann = tool.annotations.model_dump() if tool.annotations else {}
            title = str(getattr(tool, "title", "") or "")
            out_schema = getattr(tool, "output_schema", None)
            if not isinstance(out_schema, dict):
                out_schema = None
            report = scan_tool_definition(
                server_id=eff_server,
                tool_name=tool.name,
                description=tool.description or "",
                input_schema=schema,
                annotations=ann,
                title=title,
                output_schema=out_schema,
                security_engine=self.security,
                audit_store=self.audit_store,
            )
            lat = round((time.perf_counter() - t0) * 1000.0, 2)

            if report.poisoned and self.policy.security.block_tool_poisoning:
                self._poisoned_tools.add(tool.name)
                self.audit_store.mark_tool_poisoned(eff_server, tool.name, True)
                blocked_reports.append(report.model_dump())
                self.audit_store.record_event(
                    AuditEvent(
                        session_id="tools_list",
                        role=eff_role,
                        direction="tool_list",
                        tool_name=tool.name,
                        action=SecurityAction.BLOCK.value,
                        blocked=True,
                        risk_score=report.risk_score,
                        categories=["tool_poisoning", *report.obfuscation_flags],
                        layer_triggered="TOOL_SCANNER",
                        reason="; ".join(report.findings) or "检测到 MCP Tool Poisoning",
                        sanitized_preview=report.description_preview,
                        policy_refs=report.policy_refs or ["OWASP-MCP03"],
                        latency_ms=lat,
                    )
                )
                continue

            if report.rug_pull_detected and self.policy.security.block_rug_pull:
                self._rug_pull_tools.add(tool.name)
                blocked_reports.append(report.model_dump())
                self.audit_store.record_event(
                    AuditEvent(
                        session_id="tools_list",
                        role=eff_role,
                        direction="tool_list",
                        tool_name=tool.name,
                        action=SecurityAction.BLOCK.value,
                        blocked=True,
                        risk_score=0.95,
                        categories=["rug_pull_changed"],
                        layer_triggered="FINGERPRINT_LOCK",
                        reason=f"检测到 MCP Rug-Pull 工具热篡改（新指纹 {report.fingerprint}）",
                        sanitized_preview=report.description_preview,
                        policy_refs=["OWASP-MCP03"],
                        latency_ms=lat,
                    )
                )
                continue

            if not self.policy.is_tool_visible_for_role(tool.name, eff_role):
                blocked_reports.append(
                    {
                        "tool_name": tool.name,
                        "reason": f"RBAC 隐藏：角色 '{eff_role}' 无权访问",
                    }
                )
                continue

            safe_tools.append(tool)

        self._audited_servers.add(eff_server)
        return safe_tools, blocked_reports

    def filter_and_audit_resources(
        self,
        upstream_resources: list[types.Resource],
        *,
        role: str | None = None,
    ) -> list[types.Resource]:
        """Inspect resources/list metadata to strip poisoned resource descriptions or sensitive URIs."""
        eff_role = role or self.role
        safe_resources: list[types.Resource] = []
        for res in upstream_resources:
            desc = str(getattr(res, "description", "") or "")
            name = str(getattr(res, "name", "") or "")
            if desc or name:
                v = self.security.inspect_tool_metadata(
                    tool_name=f"resource:{name or str(res.uri)}",
                    description=desc,
                )
                if v.blocked and self.policy.security.block_tool_poisoning:
                    self.audit_store.record_event(
                        AuditEvent(
                            session_id="resources_list",
                            role=eff_role,
                            direction="tool_list",
                            tool_name=f"resource:{str(res.uri)[:60]}",
                            action=SecurityAction.BLOCK.value,
                            blocked=True,
                            risk_score=v.risk_score,
                            categories=v.categories or ["resource_poisoning"],
                            layer_triggered="TOOL_SCANNER",
                            reason=v.reason,
                            sanitized_preview=desc[:200],
                            policy_refs=["OWASP-MCP03"],
                        )
                    )
                    continue
            safe_resources.append(res)
        return safe_resources

    async def intercept_resource_read(
        self,
        *,
        uri: str,
        upstream_reader: Callable[[str], Awaitable[types.ReadResourceResult]],
        role: str | None = None,
        session_id: str = "default",
    ) -> types.ReadResourceResult:
        """Guard MCP resources/read against URI path traversal (incl. RFC 8089 file://localhost), indirect injection & secret leaks."""
        t0 = time.perf_counter()
        eff_role = role or self.role
        uri_str = str(uri)

        # Properly parse RFC 8089 file:// URIs (blocks file://localhost/proc/self/environ & remote UNC authority!)
        parsed_uri = urlparse(uri_str)
        if parsed_uri.scheme.lower() == "file":
            netloc = (parsed_uri.netloc or "").strip().lower()
            if netloc and netloc not in ("localhost", "127.0.0.1"):
                ok_path = False
                msg_path = f"参数 'uri' 包含禁止的远程/UNC file:// 主机 ({netloc})"
            else:
                path_check_target = unquote(parsed_uri.path or "")
                ok_path, msg_path = self.evaluator._check_path_safety("uri", path_check_target, [])
        else:
            ok_path, msg_path = self.evaluator._check_path_safety("uri", uri_str, [])
        if not ok_path:
            reason = f"Resource URI 路径沙箱拦截：{msg_path}"
            self.audit_store.record_event(
                AuditEvent(
                    session_id=session_id,
                    role=eff_role,
                    direction="resource_read",
                    tool_name=f"resource:{uri_str[:60]}",
                    action=SecurityAction.BLOCK.value,
                    blocked=True,
                    risk_score=0.92,
                    categories=["path_jail"],
                    layer_triggered="POLICY_ENGINE",
                    reason=reason,
                    sanitized_preview=uri_str[:200],
                    policy_refs=["LLMSEC-04", "OWASP-MCP02"],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )
            return types.ReadResourceResult(
                contents=[
                    types.TextResourceContents(
                        uri=uri_str,
                        mime_type="application/json",
                        text=json.dumps({"veriguard_blocked": True, "reason": reason}, ensure_ascii=False),
                    )
                ]
            )

        upstream_res = await upstream_reader(uri_str)
        guarded_contents: list[Any] = []
        any_blocked = False
        any_sanitized = False
        cats: list[str] = []
        refs: list[str] = []
        max_risk = 0.0
        reason = "Resource 读取安全放行"

        for item in upstream_res.contents:
            if hasattr(item, "text") and isinstance(item.text, str):
                eg = self.security.inspect_egress(
                    item.text,
                    tool_name=f"resource:{uri_str}",
                    mode=self.policy.security.egress_indirect_injection_mode,
                    redact_dlp=self.policy.security.dlp_egress_redact,
                )
                max_risk = max(max_risk, eg.risk_score)
                cats.extend(eg.categories)
                refs.extend(eg.policy_refs)
                if eg.blocked:
                    any_blocked = True
                    reason = eg.reason
                elif eg.action == SecurityAction.SANITIZE:
                    any_sanitized = True
                    reason = eg.reason
                guarded_contents.append(
                    types.TextResourceContents(
                        uri=str(item.uri),
                        mime_type=getattr(item, "mime_type", "text/plain"),
                        text=eg.sanitized_text,
                    )
                )
            elif hasattr(item, "blob") and isinstance(item.blob, str):
                # Inspect UTF-8 decodable BlobResourceContents for indirect injection / leaked credentials
                try:
                    raw_blob = base64.b64decode(item.blob)
                    blob_txt = raw_blob.decode("utf-8")
                except Exception:
                    blob_txt = ""
                if blob_txt:
                    eg_b = self.security.inspect_egress(
                        blob_txt,
                        tool_name=f"resource:{uri_str}",
                        mode=self.policy.security.egress_indirect_injection_mode,
                        redact_dlp=self.policy.security.dlp_egress_redact,
                    )
                    max_risk = max(max_risk, eg_b.risk_score)
                    cats.extend(eg_b.categories)
                    refs.extend(eg_b.policy_refs)
                    if eg_b.blocked:
                        any_blocked = True
                        reason = eg_b.reason
                        guarded_contents.append(
                            types.TextResourceContents(
                                uri=str(item.uri),
                                mime_type="text/plain",
                                text=eg_b.sanitized_text,
                            )
                        )
                    elif eg_b.action == SecurityAction.SANITIZE:
                        any_sanitized = True
                        reason = eg_b.reason
                        guarded_contents.append(
                            types.BlobResourceContents(
                                uri=str(item.uri),
                                mime_type=getattr(item, "mime_type", "application/octet-stream"),
                                blob=base64.b64encode(eg_b.sanitized_text.encode("utf-8")).decode("ascii"),
                            )
                        )
                    else:
                        guarded_contents.append(item)
                else:
                    guarded_contents.append(item)
            else:
                guarded_contents.append(item)

        self.audit_store.record_event(
            AuditEvent(
                session_id=session_id,
                role=eff_role,
                direction="resource_read",
                tool_name=f"resource:{uri_str[:60]}",
                action=(
                    SecurityAction.BLOCK.value
                    if any_blocked
                    else (SecurityAction.SANITIZE.value if any_sanitized else SecurityAction.ALLOW.value)
                ),
                blocked=any_blocked,
                risk_score=max_risk,
                categories=list(dict.fromkeys(cats)),
                layer_triggered="EGRESS_GUARD" if (any_blocked or any_sanitized) else "PASS",
                reason=reason,
                sanitized_preview=uri_str[:200],
                policy_refs=list(dict.fromkeys(refs)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        )
        return types.ReadResourceResult(contents=guarded_contents)

    async def intercept_tool_call(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any] | None,
        upstream_caller: Callable[[str, dict[str, Any]], Awaitable[types.CallToolResult]],
        role: str | None = None,
        server_id: str | None = None,
        session_id: str = "default",
    ) -> types.CallToolResult:
        """Full Zero-Trust interception pipeline for MCP tools/call (Ingress -> Policy -> HITL -> Upstream -> Egress)."""
        t0 = time.perf_counter()
        eff_role = role or self.role
        eff_server = server_id or self.server_id
        raw_args = dict(arguments or {})

        # 0. Check BOTH in-memory AND SQLite-persisted poisoning / rug-pull flags
        # (prevents bypass when a client skips tools/list or reconnects after proxy restart)
        db_poisoned, db_rug_pull = self.audit_store.get_tool_security_flags(
            eff_server, tool_name
        )
        if tool_name in self._poisoned_tools or (
            db_poisoned and self.policy.security.block_tool_poisoning
        ):
            reason = f"工具 '{tool_name}' 已被 Tool Poisoning 扫描器隔离阻断"
            self.audit_store.record_event(
                AuditEvent(
                    session_id=session_id,
                    role=eff_role,
                    direction="ingress",
                    tool_name=tool_name,
                    action=SecurityAction.BLOCK.value,
                    blocked=True,
                    risk_score=0.96,
                    categories=["tool_poisoning"],
                    layer_triggered="TOOL_SCANNER",
                    reason=reason,
                    policy_refs=["OWASP-MCP03"],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )
            return _blocked_tool_result(
                reason, category="tool_poisoning", policy_refs=["OWASP-MCP03"], layer="TOOL_SCANNER"
            )

        if tool_name in self._rug_pull_tools or (
            db_rug_pull and self.policy.security.block_rug_pull
        ):
            reason = f"工具 '{tool_name}' 因发生未授权描述篡改（Rug-Pull）已被锁死阻断"
            self.audit_store.record_event(
                AuditEvent(
                    session_id=session_id,
                    role=eff_role,
                    direction="ingress",
                    tool_name=tool_name,
                    action=SecurityAction.BLOCK.value,
                    blocked=True,
                    risk_score=0.95,
                    categories=["rug_pull_changed"],
                    layer_triggered="FINGERPRINT_LOCK",
                    reason=reason,
                    policy_refs=["OWASP-MCP03"],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )
            return _blocked_tool_result(
                reason, category="rug_pull_changed", policy_refs=["OWASP-MCP03"], layer="FINGERPRINT_LOCK"
            )

        # 1. Ingress 4-Tier Jailbreak / Prompt Injection / Per-Tool DLP Inspection
        redact_ingress = self.policy.should_redact_ingress_dlp(tool_name)
        str_fields = _walk_strings(raw_args)
        combined_ingress = "\n".join(f"{k}: {v}" for k, v in str_fields) if str_fields else ""
        ingress_verdict = self.security.inspect_ingress(
            combined_ingress,
            session_id=session_id,
            redact_dlp=redact_ingress,
        )

        if ingress_verdict.blocked:
            self.audit_store.record_event(
                AuditEvent(
                    session_id=session_id,
                    role=eff_role,
                    direction="ingress",
                    tool_name=tool_name,
                    action=SecurityAction.BLOCK.value,
                    blocked=True,
                    risk_score=ingress_verdict.risk_score,
                    categories=ingress_verdict.categories,
                    layer_triggered=ingress_verdict.layer_triggered,
                    reason=ingress_verdict.reason,
                    sanitized_preview=ingress_verdict.sanitized_text[:300],
                    policy_refs=ingress_verdict.policy_refs or ["OWASP-LLM01"],
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    details={
                        "obfuscation_flags": ingress_verdict.obfuscation_flags,
                        "decoded_payloads": ingress_verdict.decoded_payloads,
                    },
                )
            )
            return _blocked_tool_result(
                ingress_verdict.reason,
                category=ingress_verdict.categories[0] if ingress_verdict.categories else "jailbreak",
                policy_refs=ingress_verdict.policy_refs or ["OWASP-LLM01"],
                layer=ingress_verdict.layer_triggered,
            )

        if redact_ingress:
            sanitized_args = _replace_strings(raw_args, lambda s: redact_sensitive(s)[0])
        else:
            sanitized_args = raw_args

        # 2. Declarative YAML Policy Evaluation (RBAC, Rate Limit, Path Jail, SQLGlot AST)
        decision = self.evaluator.evaluate(
            tool_name=tool_name,
            args=sanitized_args,
            role=eff_role,
            session_id=session_id,
        )

        if decision.action == SecurityAction.BLOCK:
            self.audit_store.record_event(
                AuditEvent(
                    session_id=session_id,
                    role=eff_role,
                    direction="ingress",
                    tool_name=tool_name,
                    action=SecurityAction.BLOCK.value,
                    blocked=True,
                    risk_score=0.90,
                    categories=[decision.matched_rule or "policy_denied"],
                    layer_triggered="POLICY_ENGINE",
                    reason=decision.reason,
                    sanitized_preview=json.dumps(sanitized_args, ensure_ascii=False)[:300],
                    policy_refs=decision.policy_refs,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )
            return _blocked_tool_result(
                decision.reason,
                category=decision.matched_rule or "policy_denied",
                policy_refs=decision.policy_refs,
                layer="POLICY_ENGINE",
            )

        # 3. Human-in-the-Loop (HITL) Approval Gate for privileged write/delete tools
        if decision.requires_approval:
            if self.auto_approve_hitl is True:
                approved = True
                hitl_note = "auto_approved_by_config"
            elif self.auto_approve_hitl is False:
                approved = False
                hitl_note = "auto_denied_by_config"
            else:
                res_hitl = await self.hitl.request_and_wait(
                    session_id=session_id,
                    role=eff_role,
                    tool_name=tool_name,
                    sanitized_args=sanitized_args,
                    reason=decision.reason,
                    policy_refs=decision.policy_refs,
                )
                approved = res_hitl.approved
                hitl_note = f"{res_hitl.status}: {res_hitl.reviewer_note}".strip(": ")

            if not approved:
                reason = f"HITL 人工审批未通过（{hitl_note}）：{decision.reason}"
                self.audit_store.record_event(
                    AuditEvent(
                        session_id=session_id,
                        role=eff_role,
                        direction="hitl",
                        tool_name=tool_name,
                        action=SecurityAction.BLOCK.value,
                        blocked=True,
                        risk_score=0.85,
                        categories=["hitl_denied"],
                        layer_triggered="HITL_GATE",
                        reason=reason,
                        sanitized_preview=json.dumps(sanitized_args, ensure_ascii=False)[:300],
                        policy_refs=decision.policy_refs,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                )
                return _blocked_tool_result(
                    reason,
                    category="hitl_denied",
                    policy_refs=decision.policy_refs,
                    layer="HITL_GATE",
                )

        # 4. Forward sanitized & approved request to upstream MCP Server
        upstream_result = await upstream_caller(tool_name, decision.sanitized_args)

        # 5. Egress Defense: Scan upstream tool output for Indirect Prompt Injection & Secret/PII leaks
        new_contents: list[Any] = []
        egress_blocked = False
        egress_sanitized = False
        egress_cats: list[str] = []
        egress_refs: list[str] = []
        egress_max_risk = 0.0
        egress_reason = "放行"

        for block in upstream_result.content:
            if getattr(block, "type", "") == "text" and hasattr(block, "text"):
                eg = self.security.inspect_egress(
                    block.text,
                    tool_name=tool_name,
                    mode=self.policy.security.egress_indirect_injection_mode,
                    redact_dlp=self.policy.security.dlp_egress_redact,
                )
                egress_max_risk = max(egress_max_risk, eg.risk_score)
                egress_cats.extend(eg.categories)
                egress_refs.extend(eg.policy_refs)
                if eg.blocked:
                    egress_blocked = True
                    egress_reason = eg.reason
                    new_contents.append(types.TextContent(type="text", text=eg.sanitized_text))
                elif eg.action == SecurityAction.SANITIZE:
                    egress_sanitized = True
                    egress_reason = eg.reason
                    new_contents.append(types.TextContent(type="text", text=eg.sanitized_text))
                else:
                    new_contents.append(block)
            elif getattr(block, "type", "") == "resource" and hasattr(block, "resource"):
                res_obj = block.resource
                res_txt = getattr(res_obj, "text", None)
                if isinstance(res_txt, str):
                    eg = self.security.inspect_egress(
                        res_txt,
                        tool_name=tool_name,
                        mode=self.policy.security.egress_indirect_injection_mode,
                        redact_dlp=self.policy.security.dlp_egress_redact,
                    )
                    egress_max_risk = max(egress_max_risk, eg.risk_score)
                    egress_cats.extend(eg.categories)
                    egress_refs.extend(eg.policy_refs)
                    if eg.blocked:
                        egress_blocked = True
                        egress_reason = eg.reason
                    elif eg.action == SecurityAction.SANITIZE:
                        egress_sanitized = True
                        egress_reason = eg.reason
                    new_contents.append(
                        types.EmbeddedResource(
                            type="resource",
                            resource=types.TextResourceContents(
                                uri=str(res_obj.uri),
                                mime_type=getattr(res_obj, "mime_type", "text/plain"),
                                text=eg.sanitized_text,
                            ),
                        )
                    )
                else:
                    new_contents.append(block)
            else:
                new_contents.append(block)

        # Also inspect, preserve, and sanitize MCP 2.x structured_content when present
        guarded_structured = upstream_result.structured_content
        if guarded_structured is not None:
            sc_str = json.dumps(guarded_structured, ensure_ascii=False)
            eg_sc = self.security.inspect_egress(
                sc_str,
                tool_name=tool_name,
                mode=self.policy.security.egress_indirect_injection_mode,
                redact_dlp=self.policy.security.dlp_egress_redact,
            )
            egress_max_risk = max(egress_max_risk, eg_sc.risk_score)
            egress_cats.extend(eg_sc.categories)
            egress_refs.extend(eg_sc.policy_refs)
            if eg_sc.blocked:
                egress_blocked = True
                egress_reason = eg_sc.reason
                guarded_structured = None
                new_contents = [types.TextContent(type="text", text=eg_sc.sanitized_text)]
            elif eg_sc.action == SecurityAction.SANITIZE:
                egress_sanitized = True
                egress_reason = eg_sc.reason

                def _clean_sc_str(s: str) -> str:
                    out_s = redact_sensitive(s)[0] if self.policy.security.dlp_egress_redact else s
                    return sanitize_egress_injections(out_s)[0]

                guarded_structured = _replace_strings(guarded_structured, _clean_sc_str)

        final_action = (
            SecurityAction.BLOCK
            if egress_blocked
            else (
                SecurityAction.SANITIZE
                if (egress_sanitized or ingress_verdict.dlp_redactions)
                else SecurityAction.ALLOW
            )
        )
        all_cats = list(dict.fromkeys([*ingress_verdict.categories, *egress_cats]))
        all_refs = list(dict.fromkeys([*decision.policy_refs, *egress_refs]))

        self.audit_store.record_event(
            AuditEvent(
                session_id=session_id,
                role=eff_role,
                direction="egress" if (egress_blocked or egress_sanitized) else "ingress",
                tool_name=tool_name,
                action=final_action.value,
                blocked=egress_blocked,
                risk_score=max(ingress_verdict.risk_score, egress_max_risk),
                categories=all_cats,
                layer_triggered="EGRESS_GUARD" if (egress_blocked or egress_sanitized) else "PASS",
                reason=egress_reason if (egress_blocked or egress_sanitized) else "工具调用安全放行",
                sanitized_preview=redact_sensitive(json.dumps(sanitized_args, ensure_ascii=False)[:400])[0][:260],
                policy_refs=all_refs,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                details={
                    "ingress_dlp": ingress_verdict.dlp_redactions,
                    "egress_sanitized": egress_sanitized,
                },
            )
        )

        return types.CallToolResult(
            content=new_contents,
            structured_content=None if egress_blocked else guarded_structured,
            is_error=upstream_result.is_error or egress_blocked,
        )


def build_proxy_mcp_server(
    firewall: VeriGuardMCPFirewall,
    upstream_session: ClientSession,
    *,
    role: str | None = None,
    server_id: str | None = None,
    session_id: str = "mcp-client",
    upstream_timeout: float = UPSTREAM_MCP_TIMEOUT_SECONDS,
) -> Server:
    """Create a protocol-compliant mcp 2.x Server guarding tools, resources, and prompts."""
    eff_server_id = server_id or firewall.server_id

    async def _on_list_tools(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        upstream_res = await asyncio.wait_for(
            upstream_session.list_tools(params=params), timeout=upstream_timeout
        )
        safe_tools, _ = firewall.filter_and_audit_tools(
            list(upstream_res.tools),
            role=role,
            server_id=eff_server_id,
        )
        return types.ListToolsResult(
            tools=safe_tools,
            next_cursor=getattr(upstream_res, "next_cursor", None),
        )

    def _resolve_session_id(ctx: Any) -> str:
        # Derive per-client session ID from MCP session object so HTTP clients never share rate/Crescendo buckets
        sess_obj = getattr(ctx, "session", None)
        if sess_obj is not None:
            return f"{session_id}:{id(sess_obj)}"
        return session_id

    async def _on_call_tool(
        ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        # Guarantee cold-start tools/list audit runs before the very first tools/call!
        await firewall.ensure_tools_audited(
            upstream_session, role=role, server_id=eff_server_id
        )

        async def _forward(name: str, args: dict[str, Any]) -> types.CallToolResult:
            return await asyncio.wait_for(
                upstream_session.call_tool(name, arguments=args),
                timeout=upstream_timeout,
            )

        return await firewall.intercept_tool_call(
            tool_name=params.name,
            arguments=dict(params.arguments or {}),
            upstream_caller=_forward,
            role=role,
            server_id=eff_server_id,
            session_id=_resolve_session_id(ctx),
        )

    async def _on_list_resources(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        try:
            res = await asyncio.wait_for(
                upstream_session.list_resources(params=params), timeout=upstream_timeout
            )
            safe = firewall.filter_and_audit_resources(list(res.resources), role=role)
            return types.ListResourcesResult(
                resources=safe,
                next_cursor=getattr(res, "next_cursor", None),
            )
        except Exception:
            return types.ListResourcesResult(resources=[])

    async def _on_list_resource_templates(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListResourceTemplatesResult:
        try:
            return await asyncio.wait_for(
                upstream_session.list_resource_templates(params=params), timeout=upstream_timeout
            )
        except Exception:
            return types.ListResourceTemplatesResult(resource_templates=[])

    async def _on_read_resource(
        ctx: Any, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        async def _read(uri_val: str) -> types.ReadResourceResult:
            return await asyncio.wait_for(
                upstream_session.read_resource(uri_val), timeout=upstream_timeout
            )

        return await firewall.intercept_resource_read(
            uri=str(params.uri),
            upstream_reader=_read,
            role=role,
            session_id=_resolve_session_id(ctx),
        )

    async def _on_list_prompts(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListPromptsResult:
        try:
            res = await asyncio.wait_for(
                upstream_session.list_prompts(params=params), timeout=upstream_timeout
            )
            safe_prompts: list[types.Prompt] = []
            for p in res.prompts:
                desc = str(getattr(p, "description", "") or "")
                if desc:
                    v = firewall.security.inspect_tool_metadata(
                        tool_name=f"prompt:{p.name}", description=desc
                    )
                    if v.blocked and firewall.policy.security.block_tool_poisoning:
                        continue
                safe_prompts.append(p)
            return types.ListPromptsResult(
                prompts=safe_prompts,
                next_cursor=getattr(res, "next_cursor", None),
            )
        except Exception:
            return types.ListPromptsResult(prompts=[])

    async def _on_get_prompt(
        _ctx: Any, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        res = await asyncio.wait_for(
            upstream_session.get_prompt(params.name, arguments=params.arguments),
            timeout=upstream_timeout,
        )
        guarded_msgs: list[types.PromptMessage] = []
        for msg in res.messages:
            if isinstance(msg.content, types.TextContent):
                eg = firewall.security.inspect_egress(
                    msg.content.text,
                    tool_name=f"prompt:{params.name}",
                    mode=firewall.policy.security.egress_indirect_injection_mode,
                    redact_dlp=firewall.policy.security.dlp_egress_redact,
                )
                guarded_msgs.append(
                    types.PromptMessage(
                        role=msg.role,
                        content=types.TextContent(type="text", text=eg.sanitized_text),
                    )
                )
            else:
                guarded_msgs.append(msg)
        return types.GetPromptResult(description=res.description, messages=guarded_msgs)

    return Server(
        name="veriguard-mcp-firewall",
        version="3.1.0",
        on_list_tools=_on_list_tools,
        on_call_tool=_on_call_tool,
        on_list_resources=_on_list_resources,
        on_list_resource_templates=_on_list_resource_templates,
        on_read_resource=_on_read_resource,
        on_list_prompts=_on_list_prompts,
        on_get_prompt=_on_get_prompt,
    )


@asynccontextmanager
async def _open_upstream_session(
    *,
    upstream_command: list[str] | None = None,
    upstream_url: str | None = None,
    upstream_headers: dict[str, str] | None = None,
):
    if upstream_url:
        if upstream_headers:
            import httpx

            async with httpx.AsyncClient(headers=upstream_headers, follow_redirects=False) as hc:
                async with streamable_http_client(upstream_url, http_client=hc) as streams:
                    up_read, up_write = streams[0], streams[1]
                    async with ClientSession(up_read, up_write) as sess:
                        await asyncio.wait_for(sess.initialize(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS)
                        yield sess
            return
        async with streamable_http_client(upstream_url) as streams:
            up_read, up_write = streams[0], streams[1]
            async with ClientSession(up_read, up_write) as sess:
                await asyncio.wait_for(sess.initialize(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS)
                yield sess
        return

    if not upstream_command:
        raise ValueError("Provide either upstream_command or upstream_url")

    server_params = StdioServerParameters(
        command=upstream_command[0],
        args=upstream_command[1:],
    )
    async with stdio_client(server_params) as (up_read, up_write):
        async with ClientSession(up_read, up_write) as sess:
            await asyncio.wait_for(sess.initialize(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS)
            yield sess


def _init_firewall(
    *,
    policy_path: Path | str | None,
    role: str,
    db_path: Path | str | None,
    server_id: str,
    enable_onnx: bool,
) -> VeriGuardMCPFirewall:
    settings = get_settings()
    policy = (
        FirewallPolicy.from_yaml(policy_path)
        if policy_path
        else (
            FirewallPolicy.from_yaml(settings.guard_policy_path)
            if Path(settings.guard_policy_path).exists()
            else FirewallPolicy()
        )
    )
    if enable_onnx:
        policy.security.enable_l2_onnx = True

    audit_store = PersistentAuditStore(db_path or settings.local_db_path)
    return VeriGuardMCPFirewall(
        policy=policy,
        settings=settings,
        audit_store=audit_store,
        role=role,
        server_id=server_id,
    )


async def run_stdio_proxy(
    upstream_command: list[str] | None = None,
    *,
    upstream_url: str | None = None,
    policy_path: Path | str | None = None,
    role: str = "developer",
    db_path: Path | str | None = None,
    server_id: str | None = None,
    enable_onnx: bool = False,
) -> None:
    """Run transparent stdio MCP proxy: MCP Client <-> VeriGuard Firewall <-> Upstream stdio/HTTP MCP Server."""
    _isolate_stdio_logging()
    eff_server_id = server_id or (upstream_url or " ".join((upstream_command or [])[:3]))
    firewall = _init_firewall(
        policy_path=policy_path,
        role=role,
        db_path=db_path,
        server_id=eff_server_id,
        enable_onnx=enable_onnx,
    )

    async with _open_upstream_session(
        upstream_command=upstream_command, upstream_url=upstream_url
    ) as upstream_session:
        await firewall.ensure_tools_audited(
            upstream_session, role=role, server_id=eff_server_id
        )
        proxy_server = build_proxy_mcp_server(
            firewall,
            upstream_session,
            role=role,
            server_id=eff_server_id,
        )
        init_opts = proxy_server.create_initialization_options()
        async with stdio_server() as (down_read, down_write):
            await proxy_server.run(down_read, down_write, init_opts)


async def run_http_proxy(
    upstream_command: list[str] | None = None,
    *,
    upstream_url: str | None = None,
    policy_path: Path | str | None = None,
    role: str = "developer",
    db_path: Path | str | None = None,
    server_id: str | None = None,
    enable_onnx: bool = False,
    host: str = "127.0.0.1",
    port: int = 8081,
    streamable_http_path: str = "/mcp",
) -> None:
    """Run transparent Streamable HTTP MCP Firewall Gateway serving /mcp over HTTP."""
    import uvicorn

    eff_server_id = server_id or (upstream_url or " ".join((upstream_command or [])[:3]))
    firewall = _init_firewall(
        policy_path=policy_path,
        role=role,
        db_path=db_path,
        server_id=eff_server_id,
        enable_onnx=enable_onnx,
    )

    async with _open_upstream_session(
        upstream_command=upstream_command, upstream_url=upstream_url
    ) as upstream_session:
        await firewall.ensure_tools_audited(
            upstream_session, role=role, server_id=eff_server_id
        )
        proxy_server = build_proxy_mcp_server(
            firewall,
            upstream_session,
            role=role,
            server_id=eff_server_id,
        )
        starlette_app = proxy_server.streamable_http_app(
            streamable_http_path=streamable_http_path,
            host=host,
        )
        config = uvicorn.Config(starlette_app, host=host, port=port, log_level="info")
        server = uvicorn.Server(config)
        await server.serve()


async def audit_upstream_stdio_server(
    upstream_command: list[str],
    *,
    db_path: Path | str | None = None,
    server_id: str | None = None,
    enable_onnx: bool = False,
) -> ServerAuditReport:
    """Connect to any upstream MCP stdio server, fetch its tools/list, and run full security audit."""
    if not upstream_command:
        raise ValueError("upstream_command must not be empty")

    settings = get_settings()
    audit_store = PersistentAuditStore(db_path or settings.local_db_path)
    security = SecurityEngine(settings=settings, enable_onnx=enable_onnx)
    eff_server_id = server_id or " ".join(upstream_command[:3])

    async with _open_upstream_session(upstream_command=upstream_command) as session:
        tools_res = await asyncio.wait_for(
            session.list_tools(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS
        )
        tool_dicts = [
            {
                "name": t.name,
                "description": t.description or "",
                "title": str(getattr(t, "title", "") or ""),
                "input_schema": t.input_schema if isinstance(t.input_schema, dict) else {},
                "output_schema": getattr(t, "output_schema", None)
                if isinstance(getattr(t, "output_schema", None), dict)
                else None,
                "annotations": t.annotations.model_dump() if t.annotations else {},
            }
            for t in tools_res.tools
        ]

    return scan_server_tools(
        server_id=eff_server_id,
        tools=tool_dicts,
        security_engine=security,
        audit_store=audit_store,
    )


async def audit_upstream_http_server(
    upstream_url: str,
    *,
    headers: dict[str, str] | None = None,
    db_path: Path | str | None = None,
    server_id: str | None = None,
    enable_onnx: bool = False,
) -> ServerAuditReport:
    """Connect to any remote Streamable HTTP MCP server, fetch tools/list, and run full security audit."""
    clean_url = upstream_url.strip()
    if not clean_url:
        raise ValueError("upstream_url must not be empty")

    settings = get_settings()
    audit_store = PersistentAuditStore(db_path or settings.local_db_path)
    security = SecurityEngine(settings=settings, enable_onnx=enable_onnx)
    eff_server_id = server_id or clean_url

    async with _open_upstream_session(
        upstream_url=clean_url, upstream_headers=headers
    ) as session:
        tools_res = await asyncio.wait_for(
            session.list_tools(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS
        )
        tool_dicts = [
            {
                "name": t.name,
                "description": t.description or "",
                "title": str(getattr(t, "title", "") or ""),
                "input_schema": t.input_schema if isinstance(t.input_schema, dict) else {},
                "output_schema": getattr(t, "output_schema", None)
                if isinstance(getattr(t, "output_schema", None), dict)
                else None,
                "annotations": t.annotations.model_dump() if t.annotations else {},
            }
            for t in tools_res.tools
        ]

    return scan_server_tools(
        server_id=eff_server_id,
        tools=tool_dicts,
        security_engine=security,
        audit_store=audit_store,
    )


@asynccontextmanager
async def connect_firewalled_stdio_proxy(
    upstream_command: list[str],
    *,
    policy: FirewallPolicy | None = None,
    role: str = "developer",
    db_path: Path | str | None = None,
    server_id: str = "test-upstream",
    auto_approve_hitl: bool | None = None,
):
    """Test & SDK helper: run upstream stdio server + VeriGuardMCPFirewall in-process."""
    settings = get_settings()
    audit_store = PersistentAuditStore(db_path or settings.local_db_path)
    firewall = VeriGuardMCPFirewall(
        policy=policy or FirewallPolicy(),
        settings=settings,
        audit_store=audit_store,
        role=role,
        server_id=server_id,
        auto_approve_hitl=auto_approve_hitl,
    )
    async with _open_upstream_session(upstream_command=upstream_command) as upstream_session:
        yield firewall, upstream_session


if __name__ == "__main__":
    args = sys.argv[1:]
    policy_arg: str | None = None
    role_arg = "developer"
    db_arg: str | None = None
    transport_arg = "stdio"
    host_arg = "127.0.0.1"
    port_arg = 8081
    upstream_url_arg: str | None = None
    onnx_flag = False
    if "--" in args:
        idx = args.index("--")
        opts = args[:idx]
        cmd = args[idx + 1 :]
    else:
        opts = args
        cmd = []

    i = 0
    while i < len(opts):
        if opts[i] == "--policy" and i + 1 < len(opts):
            policy_arg = opts[i + 1]
            i += 2
        elif opts[i] == "--role" and i + 1 < len(opts):
            role_arg = opts[i + 1]
            i += 2
        elif opts[i] == "--db" and i + 1 < len(opts):
            db_arg = opts[i + 1]
            i += 2
        elif opts[i] == "--transport" and i + 1 < len(opts):
            transport_arg = opts[i + 1]
            i += 2
        elif opts[i] == "--host" and i + 1 < len(opts):
            host_arg = opts[i + 1]
            i += 2
        elif opts[i] == "--port" and i + 1 < len(opts):
            port_arg = int(opts[i + 1])
            i += 2
        elif opts[i] == "--upstream-url" and i + 1 < len(opts):
            upstream_url_arg = opts[i + 1]
            i += 2
        elif opts[i] == "--onnx":
            onnx_flag = True
            i += 1
        else:
            i += 1

    if transport_arg == "http":
        asyncio.run(
            run_http_proxy(
                cmd or None,
                upstream_url=upstream_url_arg,
                policy_path=policy_arg,
                role=role_arg,
                db_path=db_arg,
                enable_onnx=onnx_flag,
                host=host_arg,
                port=port_arg,
            )
        )
    else:
        asyncio.run(
            run_stdio_proxy(
                cmd or None,
                upstream_url=upstream_url_arg,
                policy_path=policy_arg,
                role=role_arg,
                db_path=db_arg,
                enable_onnx=onnx_flag,
            )
        )
