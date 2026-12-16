"""Routes for the 3-Lane LLM Content Safety Gateway (/v1/*, /metrics) and Relay Admin APIs."""

from __future__ import annotations

import asyncio
import secrets
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse

from veriguard.api.schemas import (
    RelayConfigUpdateRequest,
    RelayKeyActionRequest,
    RelayKeyCreateRequest,
)
from veriguard.api.state import AppContext
from veriguard.gateway.relay_proxy import _anthropic_error, _openai_error
from veriguard.security.content_policy import RelayIsolationConfig


def build_relay_router(ctx: AppContext) -> APIRouter:
    router = APIRouter()
    admin_dep = [Depends(ctx.require_admin)]

    # --- Public OpenAI & Anthropic-Compatible 3-Lane Gateway Endpoints ---
    @router.get("/v1/models")
    def openai_list_models() -> dict[str, Any]:
        return ctx.get_relay_gateway().list_models_response()

    @router.post("/v1/moderations")
    async def openai_moderations(request: Request) -> Any:
        admin_hdr = (request.headers.get("x-veriguard-admin-token") or "").strip()
        if admin_hdr and not secrets.compare_digest(admin_hdr, ctx.effective_admin_token):
            ctx.require_admin(request)
        try:
            payload = await request.json()
        except Exception:
            return _openai_error(
                400, "Malformed JSON request body.", err_type="invalid_request_error", code="invalid_json"
            )
        profile = request.headers.get("x-veriguard-profile")
        return await ctx.get_relay_gateway().handle_moderations(
            payload,
            request=request,
            profile_override=profile,
            expected_admin_token=ctx.effective_admin_token,
        )

    @router.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        gw = ctx.get_relay_gateway()
        body = await asyncio.to_thread(gw.render_prometheus_metrics)
        return PlainTextResponse(
            content=body,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @router.post("/v1/chat/completions")
    async def openai_chat_completions(request: Request) -> Any:
        try:
            payload = await request.json()
        except Exception:
            return _openai_error(
                400, "Malformed JSON request body.", err_type="invalid_request_error", code="invalid_json"
            )
        return await ctx.get_relay_gateway().handle_chat_completions(request, payload)

    @router.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Any:
        try:
            payload = await request.json()
        except Exception:
            return _anthropic_error(400, "Malformed JSON request body.")
        return await ctx.get_relay_gateway().handle_anthropic_messages(request, payload)

    @router.post("/v1/embeddings")
    async def openai_embeddings(request: Request) -> Any:
        try:
            payload = await request.json()
        except Exception:
            return _openai_error(
                400, "Malformed JSON request body.", err_type="invalid_request_error", code="invalid_json"
            )
        return await ctx.get_relay_gateway().handle_embeddings(request, payload)

    # --- Authenticated Admin Control Plane for Relay Keys, Stats & Hot-Reload YAML ---
    @router.post("/api/v1/relay/keys", dependencies=admin_dep)
    def create_relay_key(req: RelayKeyCreateRequest) -> dict[str, Any]:
        raw_key, rec = ctx.get_relay_key_store().create_key(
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

    @router.get("/api/v1/relay/keys", dependencies=admin_dep)
    def list_relay_keys(limit: int = 100) -> dict[str, Any]:
        items = ctx.get_relay_key_store().list_keys(limit=limit)
        return {"count": len(items), "keys": [k.model_dump() for k in items]}

    @router.post("/api/v1/relay/keys/{key_id}/action", dependencies=admin_dep)
    def action_relay_key(key_id: str, req: RelayKeyActionRequest) -> dict[str, Any]:
        ks = ctx.get_relay_key_store()
        if req.action == "rotate":
            rotated = ks.rotate_key(key_id)
            if rotated is None:
                raise HTTPException(status_code=404, detail="Relay API key not found")
            new_raw, rotated_rec = rotated
            return {"status": "ok", "api_key": new_raw, "record": rotated_rec.model_dump()}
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

    @router.get("/api/v1/relay/stats", dependencies=admin_dep)
    def relay_stats() -> dict[str, Any]:
        return ctx.get_relay_key_store().get_stats()

    @router.get("/api/v1/relay/logs", dependencies=admin_dep)
    def relay_logs(limit: int = 50, lane: str | None = None) -> dict[str, Any]:
        rows = ctx.get_relay_key_store().list_traffic(limit=limit, lane=lane)
        return {"count": len(rows), "logs": rows}

    @router.get("/api/v1/relay/config", dependencies=admin_dep)
    def get_relay_config() -> dict[str, Any]:
        gw = ctx.get_relay_gateway()
        return {"config": gw.config.model_dump(), "yaml": gw.config.to_yaml_str()}

    @router.put("/api/v1/relay/config", dependencies=admin_dep)
    def update_relay_config(req: RelayConfigUpdateRequest) -> dict[str, Any]:
        try:
            new_cfg = RelayIsolationConfig.from_yaml_str(req.yaml_text)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Relay YAML 配置错误：{exc}") from exc

        if not ctx.cfg.allow_remote_upstream_mutation:
            boot_cfg = ctx.get_relay_config_boot()
            boot_upstreams = boot_cfg.upstreams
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
            boot_sc = boot_cfg.safety_classifier
            new_sc = new_cfg.safety_classifier
            if (
                new_sc.provider != boot_sc.provider
                or new_sc.base_url != boot_sc.base_url
                or new_sc.api_key_env != boot_sc.api_key_env
            ):
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "Modifying safety_classifier provider/base_url/api_key_env over HTTP is disabled by default "
                        "(SSRF protection). Edit relay_isolation.yaml on the host or set ALLOW_REMOTE_UPSTREAM_MUTATION=true."
                    ),
                )
            if any(a.allow_private_url for a in new_cfg.alerts):
                raise HTTPException(
                    status_code=403,
                    detail="Enabling allow_private_url on alert webhooks over HTTP is disabled by default (SSRF protection).",
                )

        ctx.get_relay_gateway().reload_config(new_cfg)
        return {"status": "updated", "config": new_cfg.model_dump(), "yaml": new_cfg.to_yaml_str()}

    return router
