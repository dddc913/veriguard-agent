"""MCP Proxy Transport Runners (stdio & Streamable HTTP) and Upstream Server Auditors."""

from __future__ import annotations

import asyncio
import base64
import logging
import sys
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from veriguard import __version__
from veriguard.config import get_settings
from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.proxy.firewall import UPSTREAM_MCP_TIMEOUT_SECONDS, VeriGuardMCPFirewall
from veriguard.proxy.policy_schema import FirewallPolicy
from veriguard.proxy.tool_scanner import ServerAuditReport, scan_server_tools
from veriguard.security.engine import SecurityEngine
from veriguard.security.env_sandbox import build_scrubbed_subprocess_env
from veriguard.security.models import SecurityAction

logger = logging.getLogger(__name__)


def _isolate_stdio_logging() -> None:
    """Guarantee zero stray log/warning bytes touch stdout during MCP stdio JSON-RPC transport."""
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING, force=True)
    warnings.filterwarnings("ignore")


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

    def _resolve_session_id(ctx: Any) -> str:
        sess_obj = getattr(ctx, "session", None)
        if sess_obj is not None:
            return f"{session_id}:{id(sess_obj)}"
        return session_id

    async def _on_list_tools(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        upstream_res = await asyncio.wait_for(
            upstream_session.list_tools(params=params), timeout=upstream_timeout
        )
        safe_tools, _ = await asyncio.to_thread(
            firewall.filter_and_audit_tools,
            list(upstream_res.tools),
            role=role,
            server_id=eff_server_id,
        )
        return types.ListToolsResult(
            tools=safe_tools,
            next_cursor=getattr(upstream_res, "next_cursor", None),
        )

    async def _on_call_tool(
        ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        await firewall.ensure_tools_audited(upstream_session, role=role, server_id=eff_server_id)
        # Defend against mid-session dynamic tool registration / Rug-Pull if tool_name wasn't in initial tools/list
        if not await asyncio.to_thread(firewall.is_tool_known_to_firewall, eff_server_id, params.name):
            firewall.invalidate_tools_cache(eff_server_id)
            await firewall.ensure_tools_audited(upstream_session, role=role, server_id=eff_server_id)

        async def _forward(name: str, args: dict[str, Any]) -> types.CallToolResult:
            return await asyncio.wait_for(
                upstream_session.call_tool(name, arguments=args), timeout=upstream_timeout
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
            safe = await asyncio.to_thread(
                firewall.filter_and_audit_resources, list(res.resources), role=role
            )
            return types.ListResourcesResult(
                resources=safe,
                next_cursor=getattr(res, "next_cursor", None),
            )
        except Exception as exc:
            logger.debug("Upstream list_resources unavailable: %s", exc)
            return types.ListResourcesResult(resources=[])

    async def _on_list_resource_templates(
        _ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListResourceTemplatesResult:
        try:
            res = await asyncio.wait_for(
                upstream_session.list_resource_templates(params=params), timeout=upstream_timeout
            )
            safe_templates: list[types.ResourceTemplate] = []
            for tpl in res.resource_templates:
                desc = str(getattr(tpl, "description", "") or "")
                uri_tpl = str(getattr(tpl, "uri_template", "") or "")
                meta_txt = "\n".join(p for p in (desc, uri_tpl) if p)
                if meta_txt:
                    v = await asyncio.to_thread(
                        firewall.security.inspect_tool_metadata,
                        tool_name=f"resource_template:{tpl.name}",
                        description=meta_txt,
                    )
                    if v.blocked and firewall.policy.security.block_tool_poisoning:
                        await asyncio.to_thread(
                            firewall.audit_store.record_event,
                            AuditEvent(
                                session_id="resource_templates",
                                role=role or firewall.role,
                                direction="resource_list",
                                tool_name=f"resource_template:{tpl.name}",
                                action=SecurityAction.BLOCK.value,
                                blocked=True,
                                risk_score=v.risk_score,
                                categories=["resource_poisoning", *v.categories],
                                layer_triggered="TOOL_SCANNER",
                                reason=v.reason,
                                policy_refs=["OWASP-MCP03"],
                            ),
                        )
                        continue
                safe_templates.append(tpl)
            return types.ListResourceTemplatesResult(
                resource_templates=safe_templates,
                next_cursor=getattr(res, "next_cursor", None),
            )
        except Exception as exc:
            logger.debug("Upstream list_resource_templates unavailable: %s", exc)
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
                parts = [str(getattr(p, "description", "") or "")]
                for arg in getattr(p, "arguments", None) or []:
                    arg_desc = str(getattr(arg, "description", "") or "")
                    if arg_desc:
                        parts.append(f"{getattr(arg, 'name', 'arg')}: {arg_desc}")
                meta_txt = "\n".join(x for x in parts if x).strip()
                if meta_txt:
                    v = await asyncio.to_thread(
                        firewall.security.inspect_tool_metadata,
                        tool_name=f"prompt:{p.name}",
                        description=meta_txt,
                    )
                    if v.blocked and firewall.policy.security.block_tool_poisoning:
                        await asyncio.to_thread(
                            firewall.audit_store.record_event,
                            AuditEvent(
                                session_id="prompts_list",
                                role=role or firewall.role,
                                direction="prompt_list",
                                tool_name=f"prompt:{p.name}",
                                action=SecurityAction.BLOCK.value,
                                blocked=True,
                                risk_score=v.risk_score,
                                categories=["prompt_poisoning", *v.categories],
                                layer_triggered="TOOL_SCANNER",
                                reason=v.reason,
                                policy_refs=["OWASP-MCP03"],
                            ),
                        )
                        continue
                safe_prompts.append(p)
            return types.ListPromptsResult(
                prompts=safe_prompts,
                next_cursor=getattr(res, "next_cursor", None),
            )
        except Exception as exc:
            logger.debug("Upstream list_prompts unavailable: %s", exc)
            return types.ListPromptsResult(prompts=[])

    async def _on_get_prompt(
        _ctx: Any, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        eff_role = role or firewall.role
        if params.arguments:
            arg_text = " ".join(f"{k}={v}" for k, v in params.arguments.items() if v is not None)
            if arg_text.strip():
                ing = await asyncio.to_thread(
                    firewall.security.inspect_ingress,
                    arg_text,
                    session_id="prompts_get",
                )
                if ing.blocked:
                    await asyncio.to_thread(
                        firewall.audit_store.record_event,
                        AuditEvent(
                            session_id="prompts_get",
                            role=eff_role,
                            direction="ingress",
                            tool_name=f"prompt:{params.name}",
                            action=SecurityAction.BLOCK.value,
                            blocked=True,
                            risk_score=ing.risk_score,
                            categories=ing.categories,
                            layer_triggered=ing.layer_triggered,
                            reason=ing.reason,
                            policy_refs=ing.policy_refs or ["OWASP-LLM01"],
                        ),
                    )
                    return types.GetPromptResult(
                        description="Blocked by VeriGuard Prompt Guard",
                        messages=[
                            types.PromptMessage(
                                role="user",
                                content=types.TextContent(
                                    type="text",
                                    text=f"[VERIGUARD BLOCKED] Prompt arguments rejected: {ing.reason}",
                                ),
                            )
                        ],
                    )
        res = await asyncio.wait_for(
            upstream_session.get_prompt(params.name, arguments=params.arguments),
            timeout=upstream_timeout,
        )

        async def _record_prompt_egress(eg: Any) -> None:
            if eg.blocked or eg.action == SecurityAction.SANITIZE:
                await asyncio.to_thread(
                    firewall.audit_store.record_event,
                    AuditEvent(
                        session_id="prompts_get",
                        role=eff_role,
                        direction="egress",
                        tool_name=f"prompt:{params.name}",
                        action=eg.action.value,
                        blocked=eg.blocked,
                        risk_score=eg.risk_score,
                        categories=eg.categories,
                        layer_triggered=eg.layer_triggered,
                        reason=eg.reason,
                        policy_refs=eg.policy_refs or ["OWASP-LLM01"],
                    ),
                )

        guarded_msgs: list[types.PromptMessage] = []
        for msg in res.messages:
            if isinstance(msg.content, types.TextContent):
                eg = await asyncio.to_thread(
                    firewall.security.inspect_egress,
                    msg.content.text,
                    tool_name=f"prompt:{params.name}",
                    mode=firewall.policy.security.egress_indirect_injection_mode,
                    redact_dlp=firewall.policy.security.dlp_egress_redact,
                )
                await _record_prompt_egress(eg)
                guarded_msgs.append(
                    types.PromptMessage(
                        role=msg.role,
                        content=types.TextContent(type="text", text=eg.sanitized_text),
                    )
                )
            elif isinstance(msg.content, types.EmbeddedResource):
                res_obj = msg.content.resource
                res_txt = getattr(res_obj, "text", None)
                res_blob = getattr(res_obj, "blob", None)
                if isinstance(res_txt, str):
                    eg = await asyncio.to_thread(
                        firewall.security.inspect_egress,
                        res_txt,
                        tool_name=f"prompt:{params.name}",
                        mode=firewall.policy.security.egress_indirect_injection_mode,
                        redact_dlp=firewall.policy.security.dlp_egress_redact,
                    )
                    await _record_prompt_egress(eg)
                    guarded_msgs.append(
                        types.PromptMessage(
                            role=msg.role,
                            content=types.EmbeddedResource(
                                type="resource",
                                resource=types.TextResourceContents(
                                    uri=str(res_obj.uri),
                                    mime_type=getattr(res_obj, "mime_type", "text/plain"),
                                    text=eg.sanitized_text,
                                ),
                            ),
                        )
                    )
                elif isinstance(res_blob, str) and res_blob:
                    decoded_blob: str | None = None
                    try:
                        raw_bytes = base64.b64decode(res_blob, validate=False)
                        if len(raw_bytes) <= 262_144:
                            decoded_blob = raw_bytes.decode("utf-8")
                    except Exception:
                        decoded_blob = None
                    if decoded_blob is not None:
                        eg = await asyncio.to_thread(
                            firewall.security.inspect_egress,
                            decoded_blob,
                            tool_name=f"prompt:{params.name}",
                            mode=firewall.policy.security.egress_indirect_injection_mode,
                            redact_dlp=firewall.policy.security.dlp_egress_redact,
                        )
                        await _record_prompt_egress(eg)
                        re_b64 = base64.b64encode(eg.sanitized_text.encode("utf-8")).decode("ascii")
                        guarded_msgs.append(
                            types.PromptMessage(
                                role=msg.role,
                                content=types.EmbeddedResource(
                                    type="resource",
                                    resource=types.BlobResourceContents(
                                        uri=str(res_obj.uri),
                                        mime_type=getattr(res_obj, "mime_type", "application/octet-stream"),
                                        blob=re_b64,
                                    ),
                                ),
                            )
                        )
                    else:
                        guarded_msgs.append(msg)
                else:
                    guarded_msgs.append(msg)
            else:
                guarded_msgs.append(msg)
        return types.GetPromptResult(description=res.description, messages=guarded_msgs)

    return Server(
        name="veriguard-mcp-firewall",
        version=__version__,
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
    pass_env: list[str] | None = None,
    scrub_env: bool = True,
    on_tools_changed: Any = None,
) -> AsyncIterator[ClientSession]:
    async def _msg_handler(message: Any) -> None:
        if on_tools_changed is not None:
            inner = getattr(message, "root", message)
            method = getattr(inner, "method", "")
            if method == "notifications/tools/list_changed" or "ToolListChanged" in type(inner).__name__:
                try:
                    on_tools_changed()
                except Exception:
                    pass

    if upstream_url:
        if upstream_headers:
            import httpx2

            async with httpx2.AsyncClient(
                headers=upstream_headers,
                follow_redirects=False,
                timeout=httpx2.Timeout(30.0, read=300.0),
            ) as hc:
                async with streamable_http_client(upstream_url, http_client=hc) as streams:
                    up_read, up_write = streams[0], streams[1]
                    async with ClientSession(up_read, up_write, message_handler=_msg_handler) as sess:
                        await asyncio.wait_for(sess.initialize(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS)
                        yield sess
            return
        async with streamable_http_client(upstream_url) as streams:
            up_read, up_write = streams[0], streams[1]
            async with ClientSession(up_read, up_write, message_handler=_msg_handler) as sess:
                await asyncio.wait_for(sess.initialize(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS)
                yield sess
        return

    if not upstream_command:
        raise ValueError("Provide either upstream_command or upstream_url")

    child_env: dict[str, str] | None = None
    if scrub_env:
        child_env, scrubbed_keys = build_scrubbed_subprocess_env(allow_vars=pass_env or ())
        if scrubbed_keys:
            logger.debug("Scrubbed %d ambient secret env vars from child MCP server", len(scrubbed_keys))

    server_params = StdioServerParameters(
        command=upstream_command[0],
        args=upstream_command[1:],
        env=child_env,
    )
    async with stdio_client(server_params) as (up_read, up_write):
        async with ClientSession(up_read, up_write, message_handler=_msg_handler) as sess:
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
    from veriguard.config import resolve_default_guard_policy_path

    settings = get_settings()
    if policy_path:
        policy = FirewallPolicy.from_yaml(policy_path)
    elif Path(settings.guard_policy_path).is_file():
        policy = FirewallPolicy.from_yaml(settings.guard_policy_path)
    else:
        pkg_pol = resolve_default_guard_policy_path()
        policy = FirewallPolicy.from_yaml(pkg_pol) if pkg_pol.is_file() else FirewallPolicy()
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
    pass_env: list[str] | None = None,
    scrub_env: bool = True,
) -> None:
    """Run transparent stdio MCP proxy: MCP Client <-> VeriGuard Firewall <-> Upstream MCP Server."""
    _isolate_stdio_logging()
    eff_server_id = server_id or (upstream_url or " ".join((upstream_command or [])[:3]))
    firewall = _init_firewall(
        policy_path=policy_path, role=role, db_path=db_path, server_id=eff_server_id, enable_onnx=enable_onnx
    )
    async with _open_upstream_session(
        upstream_command=upstream_command,
        upstream_url=upstream_url,
        pass_env=pass_env,
        scrub_env=scrub_env,
        on_tools_changed=lambda: firewall.invalidate_tools_cache(eff_server_id),
    ) as upstream_session:
        await firewall.ensure_tools_audited(upstream_session, role=role, server_id=eff_server_id)
        proxy_server = build_proxy_mcp_server(firewall, upstream_session, role=role, server_id=eff_server_id)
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
    pass_env: list[str] | None = None,
    scrub_env: bool = True,
) -> None:
    """Run transparent Streamable HTTP MCP Firewall Gateway serving /mcp over HTTP."""
    import uvicorn

    eff_server_id = server_id or (upstream_url or " ".join((upstream_command or [])[:3]))
    firewall = _init_firewall(
        policy_path=policy_path, role=role, db_path=db_path, server_id=eff_server_id, enable_onnx=enable_onnx
    )
    async with _open_upstream_session(
        upstream_command=upstream_command,
        upstream_url=upstream_url,
        pass_env=pass_env,
        scrub_env=scrub_env,
        on_tools_changed=lambda: firewall.invalidate_tools_cache(eff_server_id),
    ) as upstream_session:
        await firewall.ensure_tools_audited(upstream_session, role=role, server_id=eff_server_id)
        proxy_server = build_proxy_mcp_server(firewall, upstream_session, role=role, server_id=eff_server_id)
        starlette_app = proxy_server.streamable_http_app(
            streamable_http_path=streamable_http_path, host=host
        )
        config = uvicorn.Config(starlette_app, host=host, port=port, log_level="info")
        await uvicorn.Server(config).serve()


async def _audit_upstream_session(
    *,
    eff_server_id: str,
    upstream_command: list[str] | None = None,
    upstream_url: str | None = None,
    upstream_headers: dict[str, str] | None = None,
    db_path: Path | str | None = None,
    enable_onnx: bool = False,
) -> ServerAuditReport:
    settings = get_settings()
    audit_store = PersistentAuditStore(db_path or settings.local_db_path)
    security = SecurityEngine(settings=settings, enable_onnx=enable_onnx)

    async with _open_upstream_session(
        upstream_command=upstream_command,
        upstream_url=upstream_url,
        upstream_headers=upstream_headers,
    ) as session:
        tools_res = await asyncio.wait_for(session.list_tools(), timeout=UPSTREAM_MCP_TIMEOUT_SECONDS)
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


async def audit_upstream_stdio_server(
    upstream_command: list[str],
    *,
    db_path: Path | str | None = None,
    server_id: str | None = None,
    enable_onnx: bool = False,
) -> ServerAuditReport:
    """Connect to an upstream stdio MCP server, fetch tools/list, and run full security audit."""
    if not upstream_command:
        raise ValueError("upstream_command must not be empty")
    return await _audit_upstream_session(
        eff_server_id=server_id or " ".join(upstream_command[:3]),
        upstream_command=upstream_command,
        db_path=db_path,
        enable_onnx=enable_onnx,
    )


async def audit_upstream_http_server(
    upstream_url: str,
    *,
    headers: dict[str, str] | None = None,
    db_path: Path | str | None = None,
    server_id: str | None = None,
    enable_onnx: bool = False,
) -> ServerAuditReport:
    """Connect to a remote Streamable HTTP MCP server, fetch tools/list, and run full security audit."""
    clean_url = upstream_url.strip()
    if not clean_url:
        raise ValueError("upstream_url must not be empty")
    return await _audit_upstream_session(
        eff_server_id=server_id or clean_url,
        upstream_url=clean_url,
        upstream_headers=headers,
        db_path=db_path,
        enable_onnx=enable_onnx,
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
) -> AsyncIterator[tuple[VeriGuardMCPFirewall, ClientSession]]:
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
