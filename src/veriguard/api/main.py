"""FastAPI Async Service: AI Relay Content Isolation Proxy (/v1/*), Zero-Trust MCP Firewall & Admin Console."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sys
import tempfile
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from veriguard.config import Settings, get_settings
from veriguard.gateway.key_store import RelayKeyStore
from veriguard.gateway.relay_proxy import (
    RelayGateway,
    _anthropic_error,
    _maybe_create_l3_llm,
    _openai_error,
)
from veriguard.kb.parser import parse_markdown_clauses
from veriguard.kb.policy_compiler import compile_policy_from_clauses, compile_policy_from_path
from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.proxy.hitl import HITLApprovalBroker
from veriguard.proxy.mcp_proxy import VeriGuardMCPFirewall, _replace_strings, audit_upstream_stdio_server
from veriguard.proxy.policy_schema import FirewallPolicy
from veriguard.proxy.tool_scanner import scan_server_tools
from veriguard.security.content_policy import IsolationLane, RelayIsolationConfig
from veriguard.security.engine import SecurityEngine
from veriguard.security.rules import redact_sensitive

logger = logging.getLogger(__name__)
STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"

MAX_BODY_CHAT = 2 * 1024 * 1024       # 2 MiB for /v1/chat/completions
MAX_BODY_MODERATION = 256 * 1024      # 256 KiB for /v1/moderations
MAX_BODY_DEFAULT = 1 * 1024 * 1024    # 1 MiB for all other endpoints
ADMIN_AUTH_MAX_FAILS = 10
ADMIN_AUTH_WINDOW_SECONDS = 300.0


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = None
    role: Literal["compliance_agent", "qa_agent"] = "compliance_agent"


class SyncRequest(BaseModel):
    target: Literal["v1", "v2"] = "v2"
    version_label: str | None = None


class RollbackRequest(BaseModel):
    target_version: str


class GuardInspectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    direction: Literal["ingress", "egress"] = "ingress"
    session_id: str | None = None
    egress_mode: Literal["block", "quarantine", "sanitize"] = "quarantine"
    enable_onnx: bool = False
    enable_embed: bool = False
    enable_l3: bool = False
    record_audit: bool = True


class ProxySimulateRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=120)
    arguments: dict[str, Any] = Field(default_factory=dict)
    role: Literal["read_only", "developer", "admin"] = "developer"
    session_id: str = "playground"
    mock_upstream_output: str | None = None


class ToolScanRequest(BaseModel):
    mode: Literal["custom", "demo_clean", "demo_poison", "demo_rug_pull"] = "demo_poison"
    server_id: str = "demo-target-mcp"
    tools: list[dict[str, Any]] = Field(default_factory=list)


class HITLDecisionRequest(BaseModel):
    approve: bool
    reviewer_note: str = ""


class HITLCreateRequest(BaseModel):
    tool_name: str
    role: str = "developer"
    session_id: str = "demo-session"
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    reason: str = "高危写操作等待人工审批"
    policy_refs: list[str] = Field(default_factory=lambda: ["LLMSEC-03", "OWASP-LLM06"])


class PolicyUpdateRequest(BaseModel):
    yaml_text: str = Field(..., min_length=10)


class PolicyCompileRequest(BaseModel):
    markdown_text: str | None = None
    source: Literal["corpus_v1", "corpus_v2", "custom"] = "corpus_v1"
    policy_name: str = "compiled-enterprise-guard"


class RelayKeyCreateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    profile: Literal["strict", "standard", "permissive"] = "strict"
    mode: Literal["inherit", "enforce", "shadow"] = "inherit"
    daily_token_limit: int = Field(default=200_000, ge=1000)
    rpm_limit: int = Field(default=60, ge=1, le=5000)
    quarantine_after_strikes: int = Field(default=2, ge=1, le=20)
    ban_after_strikes: int = Field(default=4, ge=2, le=50)
    allowed_models: list[str] = Field(default_factory=list)
    expires_at: str = ""

    @model_validator(mode="after")
    def _validate_strike_order(self) -> RelayKeyCreateRequest:
        if self.quarantine_after_strikes >= self.ban_after_strikes:
            raise ValueError("quarantine_after_strikes must be strictly less than ban_after_strikes")
        return self


class RelayKeyActionRequest(BaseModel):
    action: Literal[
        "ban",
        "unban",
        "quarantine",
        "reset_strikes",
        "decay_strike",
        "rotate",
        "set_shadow",
        "set_enforce",
        "set_inherit",
    ]


class RelayConfigUpdateRequest(BaseModel):
    yaml_text: str = Field(..., min_length=10)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    _state: dict[str, Any] = {}
    _engine_cache: dict[tuple[bool, bool, bool], SecurityEngine] = {}

    # Resolve Admin Control Plane Token (never allow unauthenticated admin access!)
    effective_admin_token = cfg.admin_token.strip()
    if not effective_admin_token:
        effective_admin_token = f"vg-admin-{secrets.token_hex(12)}"
        logger.warning(
            "VERIGUARD_ADMIN_TOKEN is not set. Generated ephemeral Admin Token for this session: %s",
            effective_admin_token,
        )

    admin_fail_windows: dict[str, deque[float]] = {}

    def require_admin(request: Request) -> None:
        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        win = admin_fail_windows.setdefault(client_ip, deque())
        while win and (now - win[0]) > ADMIN_AUTH_WINDOW_SECONDS:
            win.popleft()
        if len(win) >= ADMIN_AUTH_MAX_FAILS:
            raise HTTPException(
                status_code=429,
                detail="Too many failed Admin authentication attempts. Please retry later.",
            )

        token = request.headers.get("x-veriguard-admin-token", "").strip()
        if not token:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                token = auth[7:].strip()
        if not token or not secrets.compare_digest(token, effective_admin_token):
            win.append(now)
            if len(admin_fail_windows) > 512:
                stale = [
                    k
                    for k, dq in admin_fail_windows.items()
                    if not dq or (now - dq[-1]) > ADMIN_AUTH_WINDOW_SECONDS
                ]
                for k in stale:
                    admin_fail_windows.pop(k, None)
            try:
                get_audit_store().record_event(
                    AuditEvent(
                        session_id=f"admin-ip:{client_ip}",
                        role="unauthenticated",
                        direction="admin_auth",
                        tool_name=request.url.path,
                        action="block",
                        blocked=True,
                        risk_score=0.80,
                        categories=["admin_auth_failure"],
                        layer_triggered="ADMIN_AUTH",
                        reason=f"Failed Admin token attempt ({len(win)}/{ADMIN_AUTH_MAX_FAILS}) from {client_ip}",
                    )
                )
            except Exception:
                pass
            raise HTTPException(
                status_code=401,
                detail="Admin authentication required (provide X-VeriGuard-Admin-Token or Bearer VERIGUARD_ADMIN_TOKEN).",
            )

    def get_audit_store() -> PersistentAuditStore:
        if "audit_store" not in _state:
            _state["audit_store"] = PersistentAuditStore(cfg.local_db_path)
        return _state["audit_store"]

    def get_hitl() -> HITLApprovalBroker:
        if "hitl" not in _state:
            _state["hitl"] = HITLApprovalBroker(
                get_audit_store(),
                timeout_seconds=cfg.hitl_timeout_seconds,
                webhooks=get_relay_gateway().webhooks,
            )
        return _state["hitl"]

    def get_policy() -> FirewallPolicy:
        if "policy" not in _state:
            p = Path(cfg.guard_policy_path)
            _state["policy"] = FirewallPolicy.from_yaml(p) if p.exists() else FirewallPolicy()
        return _state["policy"]

    def get_relay_config_boot() -> RelayIsolationConfig:
        if "relay_config_boot" not in _state:
            p = Path(cfg.relay_policy_path)
            _state["relay_config_boot"] = (
                RelayIsolationConfig.from_yaml(p) if p.exists() else RelayIsolationConfig()
            )
        return _state["relay_config_boot"]

    def get_security_engine(
        *, enable_onnx: bool | None = None, enable_embed: bool | None = None, enable_l3: bool | None = None
    ) -> SecurityEngine:
        boot_rc = get_relay_config_boot()
        eff_onnx = (
            ((boot_rc.routing.enable_onnx_l2 in (True, "auto")) or cfg.enable_onnx_guard)
            if enable_onnx is None
            else enable_onnx
        )
        eff_embed = (
            cfg.enable_embedding_jailbreak_matcher if enable_embed is None else enable_embed
        )
        eff_l3 = (
            (boot_rc.routing.enable_l3_llm or cfg.enable_l2_guard)
            if enable_l3 is None
            else enable_l3
        )
        cache_key = (eff_onnx, eff_embed, eff_l3)
        if cache_key not in _engine_cache:
            base_tracker = (
                _state["shared_tracker"]
                if "shared_tracker" in _state
                else None
            )
            eng = SecurityEngine(
                settings=cfg,
                llm_client=_maybe_create_l3_llm(cfg, eff_l3),
                enable_onnx=eff_onnx,
                enable_embedding_matcher=eff_embed,
                enable_l3_llm=eff_l3,
                session_tracker=base_tracker,
                session_db_path=cfg.local_db_path,
            )
            _state["shared_tracker"] = eng.session_tracker
            _engine_cache[cache_key] = eng
        return _engine_cache[cache_key]

    def get_firewall() -> VeriGuardMCPFirewall:
        if "firewall" not in _state:
            _state["firewall"] = VeriGuardMCPFirewall(
                policy=get_policy(),
                settings=cfg,
                security_engine=get_security_engine(),
                audit_store=get_audit_store(),
                hitl_broker=get_hitl(),
                role="developer",
                server_id="veriguard-console-sim",
            )
        return _state["firewall"]

    def get_relay_key_store() -> RelayKeyStore:
        if "relay_keys" not in _state:
            _state["relay_keys"] = RelayKeyStore(cfg.local_db_path)
        return _state["relay_keys"]

    def get_relay_gateway() -> RelayGateway:
        if "relay_gateway" not in _state:
            _state["relay_gateway"] = RelayGateway(
                settings=cfg,
                config=get_relay_config_boot(),
                key_store=get_relay_key_store(),
                audit_store=get_audit_store(),
                security_engine=get_security_engine(),
            )
        return _state["relay_gateway"]

    def get_agent() -> Any:
        if "agent" not in _state:
            try:
                from veriguard.agent.graph import VeriGuardAgent
            except ImportError as exc:
                raise HTTPException(
                    status_code=501,
                    detail="Legacy Compliance RAG agent requires optional extras: pip install 'veriguard-agent[rag]'",
                ) from exc
            _state["agent"] = VeriGuardAgent(settings=cfg)
        return _state["agent"]

    def get_tracer() -> Any:
        if "tracer" not in _state:
            from veriguard.observability.tracer import ObservabilityTracer

            _state["tracer"] = ObservabilityTracer(settings=cfg)
        return _state["tracer"]

    def ensure_legacy_kb_initialized() -> Any:
        """Lazily initialize legacy compliance RAG KB only when legacy /api/v1/chat or /kb endpoints are called."""
        ag = get_agent()
        if ag.gateway.diff_mgr.get_active_version() is None:
            ag.gateway.diff_mgr.sync_directory(
                cfg.corpus_v1_dir, version="v1.0", note="initial v1.0 compliance corpus"
            )
        return ag

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Fast startup: initialize lightweight SQLite stores only (zero legacy RAG/embedding downloads!)
        get_audit_store()
        get_relay_key_store()
        gw = get_relay_gateway()
        try:
            yield
        finally:
            await gw.aclose()

    app = FastAPI(
        title="VeriGuard Zero-Trust MCP Security Firewall & 3-Lane LLM Content Safety Gateway",
        version="3.1.0",
        description="Zero-Trust MCP Firewall (stdio/HTTP) and OpenAI/Anthropic-compatible 3-Lane Content Safety Gateway",
        lifespan=lifespan,
    )
    app.state.admin_token = effective_admin_token

    origins = [o.strip() for o in cfg.cors_allowed_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["*"],
    )

    def _attach_security_headers(response: Any, path: str) -> Any:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        # Restrict wildcard CORS reflection on sensitive /api/v1/* Admin routes unless explicitly allowlisted
        if path.startswith("/api/v1/") and (origins == ["*"] or not origins):
            if (
                "access-control-allow-origin" in response.headers
                and response.headers["access-control-allow-origin"] == "*"
            ):
                del response.headers["access-control-allow-origin"]
        return response

    @app.middleware("http")
    async def security_headers_and_body_limit(request: Request, call_next):
        path = request.url.path
        if path == "/v1/moderations":
            limit = MAX_BODY_MODERATION
        elif path in ("/v1/chat/completions", "/v1/messages", "/v1/embeddings"):
            limit = MAX_BODY_CHAT
        else:
            limit = MAX_BODY_DEFAULT

        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > limit:
                    return _attach_security_headers(
                        JSONResponse(
                            status_code=413,
                            content={
                                "error": {
                                    "message": f"Request payload exceeds limit of {limit} bytes.",
                                    "type": "invalid_request_error",
                                    "code": "payload_too_large",
                                }
                            },
                        ),
                        path,
                    )
            except ValueError:
                pass

        if request.method in ("POST", "PUT", "PATCH"):
            # Stream chunks and abort immediately at `limit` bytes (prevents chunked-transfer RAM DoS!)
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > limit:
                    return _attach_security_headers(
                        JSONResponse(
                            status_code=413,
                            content={
                                "error": {
                                    "message": f"Request payload exceeds limit of {limit} bytes.",
                                    "type": "invalid_request_error",
                                    "code": "payload_too_large",
                                }
                            },
                        ),
                        path,
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)

        response = await call_next(request)
        return _attach_security_headers(response, path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        sec = get_security_engine()
        gw = get_relay_gateway()
        primary_ch = gw._resolve_upstream_channel(IsolationLane.PRIMARY)
        primary_live, primary_url, _ = gw._resolve_upstream_credentials(primary_ch)
        resp: dict[str, Any] = {
            "status": "ok",
            "version": "3.1.0",
            "admin_auth_required": True,
            "gateway_mode": gw.config.mode,
            "primary_upstream_mode": "live_http" if primary_live else "mock_sandbox",
            "primary_upstream_url": primary_url if primary_live else "mock_sandbox",
            "primary_default_model": gw.get_primary_default_model(),
            "onnx_guard_loaded": bool(sec.onnx and sec.onnx.is_available),
            "safety_classifier_provider": gw.isolation.safety_classifier.config.provider,
            "allowlist_rules": len(gw.config.allowlist),
            "alert_webhooks": len(gw.config.alerts),
            "firewall_policy": get_policy().name,
            "relay_policy": gw.config.name,
        }
        if "agent" in _state:
            mgr = _state["agent"].gateway.diff_mgr
            resp["active_kb_version"] = mgr.get_active_version()
            resp["active_clauses"] = len(mgr.store.list_all())
        return resp

    # --- 0. Public OpenAI-Compatible 3-Lane Relay Content Isolation Gateway (/v1/*) ---
    @app.get("/v1/models")
    def openai_list_models() -> dict[str, Any]:
        return get_relay_gateway().list_models_response()

    @app.post("/v1/moderations")
    async def openai_moderations(request: Request):
        # Count invalid X-VeriGuard-Admin-Token attempts toward Admin brute-force lockout!
        admin_hdr = (request.headers.get("x-veriguard-admin-token") or "").strip()
        if admin_hdr and not secrets.compare_digest(admin_hdr, effective_admin_token):
            require_admin(request)
        try:
            payload = await request.json()
        except Exception:
            return _openai_error(
                400, "Malformed JSON request body.", err_type="invalid_request_error", code="invalid_json"
            )
        profile = request.headers.get("x-veriguard-profile")
        return await get_relay_gateway().handle_moderations(
            payload,
            request=request,
            profile_override=profile,
            expected_admin_token=effective_admin_token,
        )

    @app.get("/metrics")
    def prometheus_metrics() -> PlainTextResponse:
        gw = get_relay_gateway()
        return PlainTextResponse(
            content=gw.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request):
        try:
            payload = await request.json()
        except Exception:
            return _openai_error(
                400, "Malformed JSON request body.", err_type="invalid_request_error", code="invalid_json"
            )
        return await get_relay_gateway().handle_chat_completions(request, payload)

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        try:
            payload = await request.json()
        except Exception:
            return _anthropic_error(400, "Malformed JSON request body.")
        return await get_relay_gateway().handle_anthropic_messages(request, payload)

    @app.post("/v1/embeddings")
    async def openai_embeddings(request: Request):
        try:
            payload = await request.json()
        except Exception:
            return _openai_error(
                400, "Malformed JSON request body.", err_type="invalid_request_error", code="invalid_json"
            )
        return await get_relay_gateway().handle_embeddings(request, payload)

    # --- 0b. Authenticated Admin APIs (Relay Keys, Strikes, 3-Lane Stats & YAML Config) ---
    @app.post("/api/v1/relay/keys", dependencies=[Depends(require_admin)])
    def create_relay_key(req: RelayKeyCreateRequest) -> dict[str, Any]:
        raw_key, rec = get_relay_key_store().create_key(
            label=req.label,
            profile=req.profile,
            mode=req.mode,
            daily_token_limit=req.daily_token_limit,
            rpm_limit=req.rpm_limit,
            quarantine_after_strikes=req.quarantine_after_strikes,
            ban_after_strikes=req.ban_after_strikes,
            allowed_models=req.allowed_models,
            expires_at=req.expires_at,
        )
        return {"api_key": raw_key, "record": rec.model_dump()}

    @app.get("/api/v1/relay/keys", dependencies=[Depends(require_admin)])
    def list_relay_keys(limit: int = 100) -> dict[str, Any]:
        items = get_relay_key_store().list_keys(limit=limit)
        return {"count": len(items), "keys": [k.model_dump() for k in items]}

    @app.post("/api/v1/relay/keys/{key_id}/action", dependencies=[Depends(require_admin)])
    def action_relay_key(key_id: str, req: RelayKeyActionRequest) -> dict[str, Any]:
        ks = get_relay_key_store()
        if req.action == "rotate":
            rotated = ks.rotate_key(key_id)
            if rotated is None:
                raise HTTPException(status_code=404, detail="Relay API key not found")
            new_raw, rec = rotated
            return {"status": "ok", "api_key": new_raw, "record": rec.model_dump()}
        if req.action == "ban":
            rec = ks.set_status(key_id, "banned")
        elif req.action == "quarantine":
            rec = ks.set_status(key_id, "quarantined")
        elif req.action == "decay_strike":
            rec = ks.decay_one_strike(key_id)
        elif req.action == "set_shadow":
            rec = ks.set_mode(key_id, "shadow")
        elif req.action == "set_enforce":
            rec = ks.set_mode(key_id, "enforce")
        elif req.action == "set_inherit":
            rec = ks.set_mode(key_id, "inherit")
        else:
            rec = ks.set_status(key_id, "active", reset_strikes=True)
        if rec is None:
            raise HTTPException(status_code=404, detail="Relay API key not found")
        return {"status": "ok", "record": rec.model_dump()}

    @app.get("/api/v1/relay/stats", dependencies=[Depends(require_admin)])
    def relay_stats() -> dict[str, Any]:
        return get_relay_key_store().get_stats()

    @app.get("/api/v1/relay/logs", dependencies=[Depends(require_admin)])
    def relay_logs(limit: int = 50, lane: str | None = None) -> dict[str, Any]:
        rows = get_relay_key_store().list_traffic(limit=limit, lane=lane)
        return {"count": len(rows), "logs": rows}

    @app.get("/api/v1/relay/config", dependencies=[Depends(require_admin)])
    def get_relay_config() -> dict[str, Any]:
        gw = get_relay_gateway()
        return {"config": gw.config.model_dump(), "yaml": gw.config.to_yaml_str()}

    @app.put("/api/v1/relay/config", dependencies=[Depends(require_admin)])
    def update_relay_config(req: RelayConfigUpdateRequest) -> dict[str, Any]:
        try:
            new_cfg = RelayIsolationConfig.from_yaml_str(req.yaml_text)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Relay YAML 配置错误：{exc}") from exc

        # Prevent SSRF & upstream API key exfiltration over HTTP unless explicitly allowed
        if not cfg.allow_remote_upstream_mutation:
            boot_upstreams = get_relay_config_boot().upstreams
            for ch_name, ch_cfg in new_cfg.upstreams.items():
                orig = boot_upstreams.get(ch_name)
                if orig is None or (
                    ch_cfg.base_url != orig.base_url
                    or ch_cfg.api_key_env != orig.api_key_env
                    or ch_cfg.provider != orig.provider
                ):
                    raise HTTPException(
                        status_code=403,
                        detail=(
                            "Modifying upstream base_url/provider/api_key_env over HTTP is disabled by default "
                            "(SSRF protection). Edit relay_isolation.yaml on the host or set ALLOW_REMOTE_UPSTREAM_MUTATION=true."
                        ),
                    )
            if any(a.allow_private_url for a in new_cfg.alerts):
                raise HTTPException(
                    status_code=403,
                    detail="Enabling allow_private_url on alert webhooks over HTTP is disabled by default (SSRF protection).",
                )

        get_relay_gateway().reload_config(new_cfg)
        return {"status": "updated", "config": new_cfg.model_dump(), "yaml": new_cfg.to_yaml_str()}

    # --- 1. Admin Guard Playground APIs ---
    @app.post("/api/v1/guard/inspect", dependencies=[Depends(require_admin)])
    def guard_inspect(req: GuardInspectRequest) -> dict[str, Any]:
        eng = get_security_engine(
            enable_onnx=req.enable_onnx if req.enable_onnx else None,
            enable_embed=req.enable_embed if req.enable_embed else None,
            enable_l3=req.enable_l3 if req.enable_l3 else None,
        )
        verdict = (
            eng.inspect_egress(req.text, tool_name="playground_egress", mode=req.egress_mode)
            if req.direction == "egress"
            else eng.inspect_ingress(req.text, session_id=req.session_id)
        )
        if req.record_audit:
            get_audit_store().record_event(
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

    @app.post("/api/v1/guard/session/reset", dependencies=[Depends(require_admin)])
    def reset_guard_session(session_id: str = "crescendo-demo") -> dict[str, Any]:
        get_security_engine().session_tracker.reset_session(session_id)
        return {"status": "reset", "session_id": session_id}

    # --- 2. Admin MCP Proxy Firewall Simulator & Tool Poisoning Scanner ---
    @app.post("/api/v1/proxy/simulate", dependencies=[Depends(require_admin)])
    async def proxy_simulate(req: ProxySimulateRequest) -> dict[str, Any]:
        from mcp import types

        fw = get_firewall()
        # Non-blocking simulation: still enforce tool-poisoning/rug-pull & DLP redaction before HITL queuing
        db_poisoned, db_rug_pull = fw.audit_store.get_tool_security_flags(fw.server_id, req.tool_name)
        if db_poisoned or db_rug_pull:
            return {
                "status": "blocked",
                "layer": "TOOL_SCANNER" if db_poisoned else "FINGERPRINT_LOCK",
                "reason": f"工具 '{req.tool_name}' 已被 Tool Poisoning / Rug-Pull 策略阻断",
            }
        if fw.policy._resolve_action(req.tool_name, req.role)[0] == "require_approval":
            redact_ing = fw.policy.should_redact_ingress_dlp(req.tool_name)
            ing = fw.security.inspect_ingress(
                json.dumps(req.arguments, ensure_ascii=False),
                session_id=req.session_id,
                redact_dlp=redact_ing,
            )
            if ing.blocked:
                return {"status": "blocked", "layer": ing.layer_triggered, "verdict": ing.model_dump()}
            sanitized_sim_args = (
                _replace_strings(req.arguments, lambda s: redact_sensitive(s)[0])
                if redact_ing
                else dict(req.arguments)
            )
            policy_dec = fw.evaluator.evaluate(
                tool_name=req.tool_name,
                args=sanitized_sim_args,
                role=req.role,
                session_id=req.session_id,
            )
            if policy_dec.requires_approval:
                apr_id = get_hitl().submit_request(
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

    @app.post("/api/v1/scanner/scan-tools", dependencies=[Depends(require_admin)])
    async def scan_tools_api(req: ToolScanRequest) -> dict[str, Any]:
        store = get_audit_store()
        sec = get_security_engine()
        if req.mode == "custom":
            rep = scan_server_tools(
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
            cmd.append("--rug-pull")
        rep = await audit_upstream_stdio_server(
            cmd,
            db_path=cfg.local_db_path,
            server_id=req.server_id,
            enable_onnx=cfg.enable_onnx_guard,
        )
        return rep.model_dump()

    # --- 3. Admin Persistent Audit & SSE ---
    @app.get("/api/v1/firewall/audit/stats", dependencies=[Depends(require_admin)])
    def firewall_stats() -> dict[str, Any]:
        return get_audit_store().get_stats()

    @app.get("/api/v1/firewall/audit/events", dependencies=[Depends(require_admin)])
    def firewall_events(limit: int = 50, blocked_only: bool = False) -> dict[str, Any]:
        events = get_audit_store().list_events(limit=limit, blocked_only=blocked_only)
        return {"count": len(events), "events": events}

    @app.get("/api/v1/firewall/audit/stream", dependencies=[Depends(require_admin)])
    async def firewall_audit_stream(request: Request) -> StreamingResponse:
        store = get_audit_store()

        async def _gen():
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

    # --- 4. Admin HITL Approval Queue ---
    @app.get("/api/v1/hitl/approvals", dependencies=[Depends(require_admin)])
    def list_hitl(status: str | None = None, limit: int = 50) -> dict[str, Any]:
        items = get_audit_store().list_approvals(status=status, limit=limit)
        return {"count": len(items), "approvals": items}

    @app.post("/api/v1/hitl/approvals", dependencies=[Depends(require_admin)])
    def create_hitl(req: HITLCreateRequest) -> dict[str, Any]:
        apr_id = get_hitl().submit_request(
            session_id=req.session_id,
            role=req.role,
            tool_name=req.tool_name,
            sanitized_args=req.sanitized_args,
            reason=req.reason,
            policy_refs=req.policy_refs,
        )
        return {"approval_id": apr_id, "status": "pending"}

    @app.post("/api/v1/hitl/approvals/{approval_id}/decide", dependencies=[Depends(require_admin)])
    def decide_hitl(approval_id: str, req: HITLDecisionRequest) -> dict[str, Any]:
        ok = get_hitl().decide(approval_id, approve=req.approve, reviewer_note=req.reviewer_note)
        if not ok:
            raise HTTPException(status_code=404, detail="审批单不存在或已被处理")
        rec = get_audit_store().get_approval(approval_id)
        get_audit_store().record_event(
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

    # --- 5. Admin MCP Policy YAML & Policy-to-Guardrail Compiler ---
    @app.get("/api/v1/policy/current", dependencies=[Depends(require_admin)])
    def get_current_policy() -> dict[str, Any]:
        pol = get_policy()
        return {"policy": pol.model_dump(), "yaml": pol.to_yaml_str()}

    @app.put("/api/v1/policy/current", dependencies=[Depends(require_admin)])
    def update_current_policy(req: PolicyUpdateRequest) -> dict[str, Any]:
        try:
            new_pol = FirewallPolicy.from_yaml_str(req.yaml_text)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"YAML 策略校验失败：{exc}") from exc
        _state["policy"] = new_pol
        _state.pop("firewall", None)
        return {"status": "updated", "policy": new_pol.model_dump(), "yaml": new_pol.to_yaml_str()}

    @app.post("/api/v1/policy/compile", dependencies=[Depends(require_admin)])
    def compile_policy_api(req: PolicyCompileRequest) -> dict[str, Any]:
        if req.source == "custom" and req.markdown_text:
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
            target = cfg.corpus_v1_dir if req.source == "corpus_v1" else cfg.corpus_v2_dir
            rep = compile_policy_from_path(target, policy_name=req.policy_name)

        return {
            "source": rep.source,
            "clauses_scanned": rep.clauses_scanned,
            "matched_control_clauses": rep.matched_control_clauses,
            "warnings": rep.warnings,
            "yaml": rep.policy.to_yaml_str(),
            "policy": rep.policy.model_dump(),
        }

    # --- 6. Legacy Compliance RAG Agent & Knowledge Diff APIs (Admin-Protected & Lazily Initialized) ---
    @app.post("/api/v1/chat", dependencies=[Depends(require_admin)])
    def chat(req: ChatRequest) -> dict[str, Any]:
        ag = ensure_legacy_kb_initialized()
        result = ag.invoke(query=req.query, thread_id=req.thread_id, role=req.role)
        get_tracer().record_run(result)
        return result.model_dump()

    @app.post("/api/v1/chat/stream", dependencies=[Depends(require_admin)])
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        from veriguard.agent.graph import AgentRunResult

        ag = ensure_legacy_kb_initialized()
        tr = get_tracer()

        def event_generator():
            for evt in ag.stream_events(query=req.query, thread_id=req.thread_id, role=req.role):
                if evt.get("event") == "final":
                    res = AgentRunResult.model_validate(evt["data"])
                    tr.record_run(res)
                yield f"event: {evt['event']}\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/api/v1/kb/sync", dependencies=[Depends(require_admin)])
    def kb_sync(req: SyncRequest) -> dict[str, Any]:
        ag = ensure_legacy_kb_initialized()
        target_dir = cfg.corpus_v1_dir if req.target == "v1" else cfg.corpus_v2_dir
        ver = req.version_label or ("v1.0" if req.target == "v1" else "v2.0")
        summary = ag.gateway.diff_mgr.sync_directory(target_dir, version=ver)
        return summary.model_dump()

    @app.post("/api/v1/kb/rollback", dependencies=[Depends(require_admin)])
    def kb_rollback(req: RollbackRequest) -> dict[str, Any]:
        ag = ensure_legacy_kb_initialized()
        try:
            summary = ag.gateway.diff_mgr.rollback(req.target_version)
            return summary.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/v1/kb/versions", dependencies=[Depends(require_admin)])
    def kb_versions() -> dict[str, Any]:
        ag = ensure_legacy_kb_initialized()
        return {
            "active_version": ag.gateway.diff_mgr.get_active_version(),
            "active_clauses": len(ag.gateway.diff_mgr.store.list_all()),
            "versions": ag.gateway.diff_mgr.list_versions(),
        }

    @app.get("/api/v1/audit/mcp", dependencies=[Depends(require_admin)])
    def mcp_audit_log() -> dict[str, Any]:
        ag = ensure_legacy_kb_initialized()
        return {
            "count": len(ag.gateway.policy.audit_log),
            "events": [e.model_dump() for e in ag.gateway.policy.audit_log[-50:]],
        }

    @app.get("/", response_class=HTMLResponse)
    def dashboard_ui() -> str:
        if STATIC_HTML_PATH.exists():
            return STATIC_HTML_PATH.read_text(encoding="utf-8")
        return "<h1>VeriGuard Security Firewall API</h1>"

    return app


app = create_app()
