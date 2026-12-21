"""FastAPI application factory for VeriGuard Gateway, MCP Firewall & Compliance Console."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from veriguard import __version__
from veriguard.api.routers.agent import build_agent_router
from veriguard.api.routers.firewall import build_firewall_router
from veriguard.api.routers.relay import build_relay_router
from veriguard.api.state import AppContext
from veriguard.config import Settings, get_settings
from veriguard.security.content_policy import IsolationLane

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_HTML_PATH = STATIC_DIR / "index.html"

MAX_BODY_CHAT = 2 * 1024 * 1024     # 2 MiB for /v1/chat/completions, /v1/messages, /v1/embeddings
MAX_BODY_MODERATION = 256 * 1024    # 256 KiB for /v1/moderations
MAX_BODY_DEFAULT = 1 * 1024 * 1024  # 1 MiB for all other endpoints


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    ctx = AppContext(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Fast startup: initialize lightweight SQLite stores only (no eager RAG/embedding downloads)
        ctx.get_audit_store()
        ctx.get_relay_key_store()
        gw = ctx.get_relay_gateway()
        try:
            yield
        finally:
            await gw.aclose()

    app = FastAPI(
        title="VeriGuard Runtime Safety Guardrail & MCP Firewall",
        version=__version__,
        description="Zero-Trust MCP Firewall (stdio/HTTP), 3-Lane LLM Content Safety Gateway & Compliance Review Agent",
        lifespan=lifespan,
    )
    app.state.admin_token = ctx.effective_admin_token
    app.state.ctx = ctx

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
            if response.headers.get("access-control-allow-origin") == "*":
                del response.headers["access-control-allow-origin"]
        return response

    def _payload_too_large_response(limit: int, path: str) -> JSONResponse:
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

    @app.middleware("http")
    async def security_headers_and_body_limit(request: Request, call_next: Any) -> Any:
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
                    return _payload_too_large_response(limit, path)
            except ValueError:
                logger.debug("Ignoring malformed Content-Length header on %s: %r", path, content_len)

        if request.method in ("POST", "PUT", "PATCH"):
            # Stream chunks and abort immediately at `limit` bytes to prevent chunked-transfer RAM DoS
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > limit:
                    return _payload_too_large_response(limit, path)
                chunks.append(chunk)
            request._body = b"".join(chunks)

        response = await call_next(request)
        return _attach_security_headers(response, path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        gw = ctx.get_relay_gateway()
        sec = gw.security
        primary_ch = gw._resolve_upstream_channel(IsolationLane.PRIMARY)
        primary_live, primary_url, _ = gw._resolve_upstream_credentials(primary_ch)
        resp: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "admin_auth_required": True,
            "gateway_mode": gw.config.mode,
            "primary_upstream_mode": "live_http" if primary_live else "mock_sandbox",
            "primary_upstream_url": primary_url if primary_live else "mock_sandbox",
            "primary_default_model": gw.get_primary_default_model(),
            "onnx_guard_loaded": bool(sec.onnx and sec.onnx.is_available),
            "embed_corpus_loaded": sec.embed_matcher is not None,
            "l3_llm_enabled": bool(sec.enable_l3_llm and sec.llm_client is not None),
            "l3_degraded": bool(sec.enable_l3_llm and sec.llm_client is None),
            "guard_fail_mode": sec.fail_mode,
            "safety_classifier_provider": gw.isolation.safety_classifier.config.provider,
            "safety_classifier_fail_mode": gw.isolation.safety_classifier.config.fail_mode,
            "allowlist_rules": len(gw.config.allowlist),
            "alert_webhooks": len(gw.config.alerts),
            "firewall_policy": ctx.get_policy().name,
            "relay_policy": gw.config.name,
        }
        if ctx.has_agent_loaded():
            mgr = ctx.get_agent().gateway.diff_mgr
            resp["active_kb_version"] = mgr.get_active_version()
            resp["active_clauses"] = len(mgr.store.list_all())
        return resp

    app.include_router(build_relay_router(ctx))
    app.include_router(build_firewall_router(ctx))
    app.include_router(build_agent_router(ctx))

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def dashboard_ui() -> str:
        if STATIC_HTML_PATH.exists():
            return STATIC_HTML_PATH.read_text(encoding="utf-8")
        return "<h1>VeriGuard Security Firewall API</h1>"

    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazily instantiate module-level `app` so importing `create_app` has no side effects."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
