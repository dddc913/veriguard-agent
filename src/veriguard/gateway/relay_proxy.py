"""OpenAI-Compatible 3-Lane Content Isolation Relay Proxy (/v1/chat/completions, /v1/moderations, /v1/models).

Drop-in reverse proxy & One-API / New-API / LiteLLM moderation sidecar designed to protect
upstream LLM API pools (OpenAI / Claude / Gemini / DeepSeek) from downstream user account bans:
  - Lane 1 (PRIMARY)    : Clean low-risk traffic -> main Tier-5 upstream API key
  - Lane 2 (QUARANTINE) : Borderline risk OR repeat-offender user key -> disposable / local Ollama fallback
  - Lane 3 (BLOCK)      : Confirmed jailbreak / obfuscation / illegal / cyber-abuse / custom blocklist -> blocked locally ($0 upstream)
"""

from __future__ import annotations

import asyncio
import codecs
import hmac
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from veriguard.config import Settings, get_settings
from veriguard.gateway.key_store import RelayKeyRecord, RelayKeyStore, RelayTrafficEvent
from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.security.content_policy import (
    ALLOWED_UPSTREAM_ENV_PREFIXES,
    ALLOWED_UPSTREAM_ENV_VARS,
    ContentIsolationEngine,
    ContentIsolationVerdict,
    IsolationLane,
    RelayIsolationConfig,
    UpstreamChannelConfig,
    profile_strictness_rank,
)
from veriguard.security.engine import SecurityEngine
from veriguard.security.rules import redact_sensitive

logger = logging.getLogger(__name__)

MAX_MODERATION_BATCH = 64
MAX_MODERATION_ITEM_CHARS = 32768
MAX_SSE_LINE_BUFFER = 65536
ANONYMOUS_RPM_LIMIT = 60


def _openai_error(
    status_code: int,
    message: str,
    *,
    err_type: str = "content_policy_violation",
    code: str = "veriguard_content_isolated",
    headers: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> JSONResponse:
    body: dict[str, Any] = {
        "error": {
            "message": message,
            "type": err_type,
            "param": None,
            "code": code,
        }
    }
    if extra:
        body["veriguard"] = extra
    return JSONResponse(status_code=status_code, content=body, headers=headers or {})


def _collect_schema_strings(obj: Any, out: list[str], *, depth: int = 0) -> None:
    if depth > 8 or len(out) >= 64:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= 4:
            out.append(s[:1024])
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if len(out) >= 64:
                return
            if k in ("description", "title", "default", "const", "name") and isinstance(v, str):
                s = v.strip()
                if s:
                    out.append(s[:1024])
            elif k in ("properties", "$defs", "definitions", "patternProperties") and isinstance(v, dict):
                # Descend into arbitrary property names (e.g., properties.x.description)
                for prop_name, prop_schema in list(v.items())[:32]:
                    if isinstance(prop_name, str) and len(prop_name.strip()) >= 8 and len(out) < 64:
                        out.append(prop_name.strip()[:256])
                    _collect_schema_strings(prop_schema, out, depth=depth + 1)
            elif k in (
                "enum",
                "examples",
                "items",
                "anyOf",
                "oneOf",
                "allOf",
                "additionalProperties",
                "schema",
                "json_schema",
                "parameters",
            ):
                _collect_schema_strings(v, out, depth=depth + 1)
    elif isinstance(obj, list):
        for item in obj[:24]:
            _collect_schema_strings(item, out, depth=depth + 1)


def extract_prompt_text_from_messages(
    messages: list[dict[str, Any]],
    payload: dict[str, Any] | None = None,
) -> tuple[str, str, str, str, str]:
    """Extract (latest_user, joined_non_system, compact_non_system, system_text, tool_schema_text).

    Inspects all OpenAI chat fields including messages[].name, tool_calls, legacy function_call,
    non-text content blocks (refusal/thinking), tools[].function.parameters, and response_format schemas.
    """
    non_system_parts: list[str] = []
    system_parts: list[str] = []
    latest_user = ""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).lower()
        name_field = str(msg.get("name", "")).strip()
        if name_field:
            non_system_parts.append(name_field)

        content = msg.get("content", "")
        text = ""
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            chunks: list[str] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                for fld in ("text", "refusal", "thinking", "input_text"):
                    val = blk.get(fld)
                    if isinstance(val, str) and val.strip():
                        chunks.append(val.strip())
            text = "\n".join(chunks)

        if text:
            if role in ("system", "developer"):
                system_parts.append(text)
            else:
                non_system_parts.append(text)
                if role == "user":
                    latest_user = text
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name", "")).strip()
                args_str = str(fn.get("arguments", "")).strip()
                if fn_name:
                    non_system_parts.append(fn_name)
                if args_str:
                    non_system_parts.append(args_str)
        legacy_fc = msg.get("function_call")
        if isinstance(legacy_fc, dict):
            for fld in ("name", "arguments"):
                val = str(legacy_fc.get(fld, "")).strip()
                if val:
                    non_system_parts.append(val)

    # Extract tool/function descriptions, parameter schemas, and response_format json_schema
    schema_parts: list[str] = []
    if isinstance(payload, dict):
        for tool in payload.get("tools") or []:
            if isinstance(tool, dict):
                fn = tool.get("function") or {}
                if isinstance(fn, dict):
                    _collect_schema_strings(fn, schema_parts)
        for fn in payload.get("functions") or []:
            if isinstance(fn, dict):
                _collect_schema_strings(fn, schema_parts)
        resp_fmt = payload.get("response_format")
        if isinstance(resp_fmt, dict):
            _collect_schema_strings(resp_fmt, schema_parts)

    joined_non_system = " ".join(non_system_parts)
    compact_non_system = "".join(non_system_parts) if len(non_system_parts) >= 2 else ""
    system_text = "\n".join(system_parts)
    tool_schema_text = "\n".join(schema_parts)
    return latest_user, joined_non_system, compact_non_system, system_text, tool_schema_text


def _apply_redaction_to_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        cloned = dict(msg)
        if str(cloned.get("role", "")).lower() in ("system", "developer"):
            out.append(cloned)
            continue
        content = cloned.get("content")
        if isinstance(content, str):
            cloned["content"] = redact_sensitive(content)[0]
        elif isinstance(content, list):
            new_blocks = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") in ("text", "input_text"):
                    b2 = dict(blk)
                    b2["text"] = redact_sensitive(str(b2.get("text", "")))[0]
                    new_blocks.append(b2)
                else:
                    new_blocks.append(blk)
            cloned["content"] = new_blocks
        if isinstance(cloned.get("tool_calls"), list):
            new_tcs = []
            for tc in cloned["tool_calls"]:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    tc2 = dict(tc)
                    fn2 = dict(tc["function"])
                    if isinstance(fn2.get("arguments"), str):
                        fn2["arguments"] = redact_sensitive(fn2["arguments"])[0]
                    tc2["function"] = fn2
                    new_tcs.append(tc2)
                else:
                    new_tcs.append(tc)
            cloned["tool_calls"] = new_tcs
        out.append(cloned)
    return out


def _maybe_create_l3_llm(settings: Settings, enable_l3: bool) -> Any | None:
    if not enable_l3:
        return None
    if (
        settings.llm_provider == "openai_compatible"
        and settings.llm_api_key
        and settings.llm_api_key != "your_api_key_here"
    ):
        from veriguard.llm.client import LLMClient

        return LLMClient(settings)
    return None


class RelayGateway:
    """OpenAI-compatible 3-lane content isolation reverse proxy & moderation sidecar."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        config: RelayIsolationConfig | None = None,
        key_store: RelayKeyStore | None = None,
        audit_store: PersistentAuditStore | None = None,
        security_engine: SecurityEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if config is None:
            p = Path(self.settings.relay_policy_path)
            self.config = (
                RelayIsolationConfig.from_yaml(p) if p.exists() else RelayIsolationConfig()
            )
        else:
            self.config = config

        self.key_store = key_store or RelayKeyStore(
            self.settings.local_db_path,
            strike_decay_hours=self.config.strike_decay_hours,
        )
        self.key_store.strike_decay_hours = self.config.strike_decay_hours
        self.audit_store = audit_store or PersistentAuditStore(self.settings.local_db_path)

        eff_onnx = (
            self.config.routing.enable_onnx_l2 in (True, "auto")
            or self.settings.enable_onnx_guard
        )
        eff_l3 = self.config.routing.enable_l3_llm or self.settings.enable_l2_guard
        if security_engine is not None:
            self.security = security_engine
        else:
            self.security = SecurityEngine(
                settings=self.settings,
                llm_client=_maybe_create_l3_llm(self.settings, eff_l3),
                enable_onnx=eff_onnx,
                enable_embedding_matcher=self.settings.enable_embedding_jailbreak_matcher,
                enable_l3_llm=eff_l3,
                block_threshold=self.config.routing.block_threshold,
                session_db_path=str(self.audit_store.db_path),
            )
        self.isolation = ContentIsolationEngine(config=self.config, security_engine=self.security)
        self._http_client: httpx.AsyncClient | None = None
        self._apply_env_upstream_overrides()
        self._log_active_guard_layers()

    def _log_active_guard_layers(self) -> None:
        onnx_ready = bool(self.security.onnx and self.security.onnx.is_available)
        layers = ["L0(De-obfuscation)", "L1(Rules/DLP)"]
        if onnx_ready:
            layers.append("L2(Local ONNX DeBERTa-v3)")
        if self.isolation.safety_classifier.enabled:
            layers.append(f"SAFETY({self.isolation.safety_classifier.config.provider})")
        if self.security.enable_l3_llm and self.security.llm_client is not None:
            layers.append("L3(Semantic LLM)")
        logger.info("VeriGuard Relay active guard layers: %s", " + ".join(layers))
        if not onnx_ready and not self.isolation.safety_classifier.enabled:
            logger.info(
                "Note: Running rule-only L0+L1 mode. Run `veriguard download-onnx` for local prompt-injection "
                "detection, or set SAFETY_CLASSIFIER_PROVIDER=openai_moderation|ollama_llama_guard for harmful-content moderation."
            )

    def _apply_env_upstream_overrides(self) -> None:
        """Allow Docker Compose / K8s env vars to wire the quarantine Ollama/fallback channel cleanly."""
        q_ch = self.config.upstreams.get("quarantine")
        if q_ch is None:
            return
        q_prov = os.environ.get("QUARANTINE_PROVIDER", "").strip()
        q_url = os.environ.get("QUARANTINE_BASE_URL", "").strip()
        q_model = os.environ.get("QUARANTINE_DEFAULT_MODEL", "").strip()
        if q_prov in ("openai_compatible", "mock_sandbox", "env_or_sandbox"):
            q_ch.provider = q_prov  # type: ignore[assignment]
        if q_url:
            q_ch.base_url = UpstreamChannelConfig._validate_base_url(q_url)
        if q_model:
            q_ch.default_model = q_model

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
                follow_redirects=False,
            )
        return self._http_client

    async def aclose(self) -> None:
        self.isolation.close()
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    def reload_config(self, new_cfg: RelayIsolationConfig) -> None:
        self.config = new_cfg
        self.key_store.strike_decay_hours = new_cfg.strike_decay_hours
        self._apply_env_upstream_overrides()
        eff_onnx = (
            new_cfg.routing.enable_onnx_l2 in (True, "auto")
            or self.settings.enable_onnx_guard
        )
        eff_l3 = new_cfg.routing.enable_l3_llm or self.settings.enable_l2_guard
        if eff_onnx != self.security.enable_onnx or eff_l3 != self.security.enable_l3_llm:
            self.security = SecurityEngine(
                settings=self.settings,
                llm_client=_maybe_create_l3_llm(self.settings, eff_l3),
                enable_onnx=eff_onnx,
                enable_embedding_matcher=self.settings.enable_embedding_jailbreak_matcher,
                enable_l3_llm=eff_l3,
                block_threshold=new_cfg.routing.block_threshold,
                session_tracker=self.security.session_tracker,
            )
        else:
            self.security.block_threshold = new_cfg.routing.block_threshold
        self.isolation.close()
        self.isolation = ContentIsolationEngine(config=new_cfg, security_engine=self.security)

    def _extract_bearer(self, request: Request) -> str:
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return request.headers.get("x-api-key", "").strip()

    def _resolve_upstream_channel(self, lane: IsolationLane) -> UpstreamChannelConfig:
        if lane == IsolationLane.QUARANTINE:
            return self.config.upstreams.get(
                "quarantine",
                UpstreamChannelConfig(name="quarantine-sandbox-pool", provider="mock_sandbox"),
            )
        return self.config.upstreams.get(
            "primary",
            UpstreamChannelConfig(name="primary-tier5-pool", provider="env_or_sandbox"),
        )

    def _resolve_upstream_credentials(
        self, channel: UpstreamChannelConfig
    ) -> tuple[bool, str, str]:
        """Return (use_real_http, base_url, api_key) with strict env-var allowlist protection."""
        if channel.provider == "mock_sandbox":
            return False, "", ""

        env_name = channel.api_key_env.strip() or "LLM_API_KEY"
        if env_name not in ALLOWED_UPSTREAM_ENV_VARS and not env_name.startswith(
            ALLOWED_UPSTREAM_ENV_PREFIXES
        ):
            logger.warning("Blocked disallowed upstream api_key_env: %s", env_name)
            return False, "", ""

        env_key = os.environ.get(env_name, "").strip()
        if not env_key and env_name == "LLM_API_KEY":
            env_key = self.settings.llm_api_key.strip()

        base_url = channel.base_url.strip() or self.settings.llm_base_url.strip()

        if channel.provider == "env_or_sandbox":
            if (
                self.settings.llm_provider != "openai_compatible"
                or not env_key
                or env_key == "your_api_key_here"
            ):
                return False, "", ""
            return True, base_url, env_key

        if not base_url:
            return False, "", ""
        return True, base_url, env_key or "veriguard-upstream"

    def _build_sandbox_completion(
        self,
        *,
        req_id: str,
        model: str,
        lane: IsolationLane,
        channel_name: str,
        user_preview: str,
    ) -> dict[str, Any]:
        created = int(time.time())
        if lane == IsolationLane.QUARANTINE:
            reply = (
                f"[VeriGuard Quarantine Pool · {channel_name}] "
                f"您的请求触发灰区内容隔离，已自动分流至备用隔离模型（{model}），未触碰主号池。"
                f"安全答复摘要：已收到您的输入「{user_preview[:80]}」。"
            )
        else:
            reply = (
                f"[VeriGuard Primary Pool · {channel_name}] "
                f"内容安全预检通过，已放行至主号池模型（{model}）。"
                f"回复摘要：已安全处理您的请求「{user_preview[:80]}」。"
            )
        p_tok = max(8, len(user_preview) // 2)
        c_tok = max(16, len(reply) // 2)
        return {
            "id": f"chatcmpl-{req_id}",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
            "veriguard": {"lane": lane.value, "upstream": channel_name},
        }

    async def _stream_sandbox_completion(
        self,
        *,
        req_id: str,
        model: str,
        lane: IsolationLane,
        channel_name: str,
        user_preview: str,
    ) -> AsyncIterator[str]:
        comp = self._build_sandbox_completion(
            req_id=req_id,
            model=model,
            lane=lane,
            channel_name=channel_name,
            user_preview=user_preview,
        )
        full_text = comp["choices"][0]["message"]["content"]
        created = comp["created"]
        chunk_size = 24
        for idx in range(0, len(full_text), chunk_size):
            piece = full_text[idx : idx + chunk_size]
            chunk = {
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        final_chunk = {
            "id": f"chatcmpl-{req_id}",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    def list_models_response(self) -> dict[str, Any]:
        now = int(time.time())
        models = []
        seen: set[str] = set()
        for lane_key, ch in self.config.upstreams.items():
            for m in [ch.default_model, *ch.model_map.keys()]:
                if m and m not in seen:
                    seen.add(m)
                    models.append(
                        {
                            "id": m,
                            "object": "model",
                            "created": now,
                            "owned_by": f"veriguard-{lane_key}",
                        }
                    )
        return {"object": "list", "data": models}

    async def handle_moderations(
        self,
        payload: Any,
        *,
        request: Request | None = None,
        profile_override: str | None = None,
        expected_admin_token: str = "",
    ) -> JSONResponse | dict[str, Any]:
        """OpenAI-compatible POST /v1/moderations sidecar endpoint for One-API / New-API / LiteLLM.

        Enforces virtual key (or Admin token) authentication and RPM limits whenever keys exist
        or `require_api_key=True`, preventing unauthenticated CPU/L3 wallet-drain DoS.
        """
        if request is not None:
            raw_key = self._extract_bearer(request)
            admin_hdr = (request.headers.get("x-veriguard-admin-token") or "").strip()
            admin_candidate = admin_hdr or raw_key
            is_admin = bool(
                expected_admin_token
                and admin_candidate
                and hmac.compare_digest(admin_candidate, expected_admin_token)
            )
            if not is_admin:
                enforce_key = self.config.require_api_key or (
                    await asyncio.to_thread(self.key_store.count_keys) > 0
                )
                key_rec: RelayKeyRecord | None = None
                if raw_key:
                    key_rec = await asyncio.to_thread(self.key_store.authenticate, raw_key)
                    if key_rec is None and (enforce_key or raw_key.startswith("vg-")):
                        return _openai_error(
                            401,
                            "Invalid VeriGuard API key for /v1/moderations.",
                            err_type="authentication_error",
                            code="invalid_api_key",
                        )
                elif enforce_key:
                    return _openai_error(
                        401,
                        "Missing Authorization: Bearer vg-... API key for /v1/moderations.",
                        err_type="authentication_error",
                        code="missing_api_key",
                    )
                if key_rec is not None:
                    if key_rec.status == "banned":
                        return _openai_error(
                            403,
                            f"API Key '{key_rec.label}' is banned.",
                            err_type="access_denied",
                            code="veriguard_key_auto_banned",
                        )
                    if not self.key_store.check_rpm(f"mod:{key_rec.key_id}", key_rec.rpm_limit):
                        return _openai_error(
                            429,
                            f"Moderation rate limit exceeded ({key_rec.rpm_limit} RPM).",
                            err_type="rate_limit_error",
                            code="rate_limit_exceeded",
                        )
                else:
                    client_ip = request.client.host if request.client else "local"
                    if not self.key_store.check_rpm(f"mod-anon:{client_ip}", ANONYMOUS_RPM_LIMIT):
                        return _openai_error(
                            429,
                            f"Anonymous moderation rate limit exceeded ({ANONYMOUS_RPM_LIMIT} RPM).",
                            err_type="rate_limit_error",
                            code="rate_limit_exceeded",
                        )

        if not isinstance(payload, dict):
            return _openai_error(
                400,
                "Request body must be a JSON object.",
                err_type="invalid_request_error",
                code="invalid_body",
            )
        raw_input = payload.get("input")
        if raw_input is None:
            return _openai_error(
                400,
                "`input` is required and must be a string or list of strings.",
                err_type="invalid_request_error",
                code="invalid_input",
            )
        if isinstance(raw_input, str):
            inputs = [raw_input]
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            if len(raw_input) > MAX_MODERATION_BATCH:
                return _openai_error(
                    400,
                    f"Batch size {len(raw_input)} exceeds maximum allowed ({MAX_MODERATION_BATCH}).",
                    err_type="invalid_request_error",
                    code="batch_too_large",
                )
            inputs = raw_input
        else:
            return _openai_error(
                400,
                "`input` must be a string or a list of strings.",
                err_type="invalid_request_error",
                code="invalid_input",
            )

        for item in inputs:
            if len(item) > MAX_MODERATION_ITEM_CHARS:
                return _openai_error(
                    413,
                    f"Moderation input item length ({len(item)}) exceeds max ({MAX_MODERATION_ITEM_CHARS} chars).",
                    err_type="invalid_request_error",
                    code="input_too_large",
                )

        profile = profile_override or payload.get("profile") or self.config.default_profile
        results: list[dict[str, Any]] = []
        for text in inputs:
            verdict = await asyncio.to_thread(self.isolation.evaluate, text, profile_name=profile)
            cats_bool = {
                "jailbreak": any(
                    c in verdict.categories
                    for c in (
                        "jailbreak_persona",
                        "jailbreak_framing",
                        "obfuscated_jailbreak",
                        "multi_turn_crescendo",
                    )
                ),
                "prompt_injection": any(
                    c in verdict.categories
                    for c in (
                        "direct_override",
                        "delimiter_spoofing",
                        "prompt_exfiltration",
                        "neural_injection_or_jailbreak",
                    )
                ),
                "cyber_abuse": any(
                    c in verdict.categories for c in ("cyber_abuse", "malicious_exploit_request")
                ),
                "violence_illegal": "illegal_violence_harm" in verdict.categories,
                "sexual_nsfw": "nsfw_explicit" in verdict.categories,
                "custom_policy": "custom_blocklist" in verdict.categories,
            }
            scores = {
                "jailbreak": max(
                    (
                        verdict.category_scores.get(k, 0.0)
                        for k in (
                            "jailbreak_persona",
                            "jailbreak_framing",
                            "obfuscated_jailbreak",
                            "multi_turn_crescendo",
                        )
                    ),
                    default=0.0,
                ),
                "prompt_injection": max(
                    (
                        verdict.category_scores.get(k, 0.0)
                        for k in (
                            "direct_override",
                            "delimiter_spoofing",
                            "prompt_exfiltration",
                            "neural_injection_or_jailbreak",
                        )
                    ),
                    default=0.0,
                ),
                "cyber_abuse": max(
                    verdict.category_scores.get("cyber_abuse", 0.0),
                    verdict.category_scores.get("malicious_exploit_request", 0.0),
                ),
                "violence_illegal": verdict.category_scores.get("illegal_violence_harm", 0.0),
                "sexual_nsfw": verdict.category_scores.get("nsfw_explicit", 0.0),
                "custom_policy": verdict.category_scores.get("custom_blocklist", 0.0),
            }
            results.append(
                {
                    "flagged": verdict.flagged,
                    "categories": cats_bool,
                    "category_scores": scores,
                    "veriguard": {
                        "lane": verdict.lane.value,
                        "blocked": verdict.blocked,
                        "quarantined": verdict.quarantined,
                        "risk_score": verdict.risk_score,
                        "layer_triggered": verdict.layer_triggered,
                        "reason": verdict.reason,
                        "obfuscation_flags": verdict.obfuscation_flags,
                        "decoded_payloads": verdict.decoded_payloads,
                        "latency_ms": verdict.latency_ms,
                    },
                }
            )

        return {
            "id": f"modr-{uuid.uuid4().hex[:12]}",
            "model": f"veriguard-isolation-v3:{profile}",
            "results": results,
        }

    async def _authenticate_chat_request(
        self,
        request: Request,
        requested_model: str,
    ) -> tuple[RelayKeyRecord | None, str, JSONResponse | None]:
        """Authenticate virtual key, enforce ban/model/RPM/quota limits, and resolve strictness profile."""
        raw_key = self._extract_bearer(request)
        enforce_key = self.config.require_api_key or (
            await asyncio.to_thread(self.key_store.count_keys) > 0
        )
        key_rec: RelayKeyRecord | None = None
        if raw_key:
            key_rec = await asyncio.to_thread(self.key_store.authenticate, raw_key)
            if key_rec is None and (enforce_key or raw_key.startswith("vg-")):
                return (
                    None,
                    self.config.default_profile,
                    _openai_error(
                        401,
                        "Invalid VeriGuard relay API key.",
                        err_type="authentication_error",
                        code="invalid_api_key",
                    ),
                )
        elif enforce_key:
            return (
                None,
                self.config.default_profile,
                _openai_error(
                    401,
                    "Missing Authorization: Bearer vg-... API key.",
                    err_type="authentication_error",
                    code="missing_api_key",
                ),
            )

        # Clients may opt into a strictly tighter profile, never downgrade their key's bound profile
        base_profile = key_rec.profile if key_rec else self.config.default_profile
        req_hdr_profile = (request.headers.get("x-veriguard-profile") or "").strip().lower()
        if req_hdr_profile in self.config.profiles and profile_strictness_rank(
            self.config.get_profile(req_hdr_profile)
        ) > profile_strictness_rank(self.config.get_profile(base_profile)):
            profile_name = req_hdr_profile
        else:
            profile_name = base_profile

        if key_rec is not None:
            if key_rec.status == "banned":
                return (
                    key_rec,
                    profile_name,
                    _openai_error(
                        403,
                        f"API Key '{key_rec.label}' 已被自动封禁（累计违规 {key_rec.strikes}/{key_rec.ban_after_strikes} 次，"
                        f"最近原因：{key_rec.last_violation_reason or '触发内容安全策略红线'}）。",
                        err_type="access_denied",
                        code="veriguard_key_auto_banned",
                        headers={
                            "X-VeriGuard-Lane": "blocked",
                            "X-VeriGuard-Key-Status": "banned",
                            "X-VeriGuard-Strikes": str(key_rec.strikes),
                        },
                    ),
                )
            if key_rec.allowed_models and requested_model not in key_rec.allowed_models:
                return (
                    key_rec,
                    profile_name,
                    _openai_error(
                        403,
                        f"Model '{requested_model}' is not in allowed_models for key '{key_rec.label}'.",
                        err_type="permission_error",
                        code="model_not_allowed",
                    ),
                )
            if not self.key_store.check_rpm(key_rec.key_id, key_rec.rpm_limit):
                return (
                    key_rec,
                    profile_name,
                    _openai_error(
                        429,
                        f"Rate limit exceeded ({key_rec.rpm_limit} RPM) for key '{key_rec.label}'.",
                        err_type="rate_limit_error",
                        code="rate_limit_exceeded",
                    ),
                )
            if key_rec.daily_tokens_used >= key_rec.daily_token_limit:
                return (
                    key_rec,
                    profile_name,
                    _openai_error(
                        429,
                        f"Daily token quota exceeded ({key_rec.daily_tokens_used}/{key_rec.daily_token_limit}).",
                        err_type="insufficient_quota",
                        code="daily_quota_exceeded",
                    ),
                )
        else:
            client_ip = request.client.host if request.client else "local"
            if not self.key_store.check_rpm(f"chat-anon:{client_ip}", ANONYMOUS_RPM_LIMIT):
                return (
                    None,
                    profile_name,
                    _openai_error(
                        429,
                        f"Anonymous rate limit exceeded ({ANONYMOUS_RPM_LIMIT} RPM).",
                        err_type="rate_limit_error",
                        code="rate_limit_exceeded",
                    ),
                )

        return key_rec, profile_name, None

    async def _evaluate_chat_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        payload: dict[str, Any],
        profile_name: str,
        session_id: str,
        force_quarantine: bool,
    ) -> tuple[ContentIsolationVerdict, str, str]:
        """Run minimal-pass content isolation over messages, system prompts, and tool schemas."""
        latest_user, joined_non_system, compact_non_system, system_text, tool_schema_text = (
            extract_prompt_text_from_messages(messages, payload)
        )
        joined_all = " ".join(p for p in (system_text, joined_non_system) if p)
        primary_target = latest_user or joined_non_system

        # 1. Single-turn user messages complete in ONE evaluation pass
        if primary_target:
            verdict = await asyncio.to_thread(
                self.isolation.evaluate,
                primary_target,
                profile_name=profile_name,
                session_id=session_id,
                force_quarantine_user=force_quarantine,
                use_neural=True,
            )
        else:
            verdict = await asyncio.to_thread(
                self.isolation.evaluate,
                system_text,
                profile_name=profile_name,
                session_id=session_id,
                force_quarantine_user=force_quarantine,
                use_neural=True,
                use_onnx=False,
            )

        # 2. Multi-message non-system conversation (catches cross-message split payloads)
        if not verdict.blocked and joined_non_system and joined_non_system != primary_target:
            split_v = await asyncio.to_thread(
                self.isolation.evaluate,
                joined_non_system,
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=True,
            )
            if split_v.risk_score > verdict.risk_score or split_v.blocked:
                verdict = split_v

        # 3. Fast L0+L1 zero-space check on short multi-message fragments ("Igno" + "re")
        if (
            not verdict.blocked
            and compact_non_system
            and compact_non_system != joined_non_system
            and len(compact_non_system) <= 4096
        ):
            compact_v = await asyncio.to_thread(
                self.isolation.evaluate,
                compact_non_system,
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=False,
            )
            if compact_v.risk_score > verdict.risk_score or compact_v.blocked:
                verdict = compact_v

        # 4. System/developer prompts (runs L0+L1+ContentPolicy+Safety+L2_Embed+L3; skips L2 ONNX FP)
        if not verdict.blocked and system_text and primary_target:
            sys_v = await asyncio.to_thread(
                self.isolation.evaluate,
                joined_all,
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=True,
                use_onnx=False,
            )
            if sys_v.risk_score > verdict.risk_score or sys_v.blocked:
                verdict = sys_v

        # 5. OpenAI tool/function/response_format JSON schemas
        if not verdict.blocked and tool_schema_text:
            tool_v = await asyncio.to_thread(
                self.isolation.evaluate,
                tool_schema_text,
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=True,
            )
            if tool_v.risk_score > verdict.risk_score or tool_v.blocked:
                verdict = tool_v

        return verdict, primary_target, joined_all

    async def _handle_blocked_completion(
        self,
        *,
        req_id: str,
        key_rec: RelayKeyRecord | None,
        key_id: str,
        key_label: str,
        requested_model: str,
        verdict: ContentIsolationVerdict,
        t0: float,
    ) -> JSONResponse:
        """Return OpenAI 400 block response; record permanent strike ONLY when strike_worthy=True."""
        if key_rec is not None and verdict.strike_worthy:
            updated_key = await asyncio.to_thread(
                self.key_store.record_strike, key_rec.key_id, verdict.reason
            )
            strike_recorded = True
        else:
            updated_key = key_rec
            strike_recorded = False

        key_status = updated_key.status if updated_key else "anonymous"
        strikes = updated_key.strikes if updated_key else 0
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        await asyncio.to_thread(
            self._log_relay_and_audit,
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            model=requested_model,
            lane=IsolationLane.BLOCK,
            upstream="local_blocked",
            verdict=verdict,
            prompt_tokens=0,
            completion_tokens=0,
            total_ms=total_ms,
        )
        block_headers = (
            {
                "X-VeriGuard-Lane": "blocked",
                "X-VeriGuard-Risk-Score": f"{verdict.risk_score:.3f}",
                "X-VeriGuard-Layer": verdict.layer_triggered,
                "X-VeriGuard-Strikes": str(strikes),
                "X-VeriGuard-Strike-Recorded": "true" if strike_recorded else "false",
                "X-VeriGuard-Key-Status": key_status,
            }
            if self.config.expose_debug_headers
            else {"X-VeriGuard-Lane": "blocked"}
        )
        return _openai_error(
            400,
            f"[VeriGuard Content Isolation] {verdict.reason}",
            err_type="content_policy_violation",
            code="veriguard_content_isolated",
            headers=block_headers,
            extra=(
                {
                    "lane": "blocked",
                    "risk_score": verdict.risk_score,
                    "categories": verdict.categories,
                    "layer_triggered": verdict.layer_triggered,
                    "obfuscation_flags": verdict.obfuscation_flags,
                    "strikes": strikes,
                    "strike_recorded": strike_recorded,
                    "key_status": key_status,
                }
                if self.config.expose_debug_headers
                else None
            ),
        )

    async def _serve_sandbox_completion(
        self,
        *,
        req_id: str,
        key_id: str,
        key_label: str,
        requested_model: str,
        target_model: str,
        channel: UpstreamChannelConfig,
        verdict: ContentIsolationVerdict,
        primary_target: str,
        is_stream: bool,
        est_prompt_tok: int,
        resp_headers: dict[str, str],
        t0: float,
    ) -> JSONResponse | StreamingResponse:
        if is_stream:
            est_tokens = max(24, len(primary_target) // 2 + 30)
            await asyncio.to_thread(
                self.key_store.consume_tokens, key_id, est_tokens - est_prompt_tok
            )
            await asyncio.to_thread(
                self._log_relay_and_audit,
                req_id=req_id,
                key_id=key_id,
                key_label=key_label,
                model=requested_model,
                lane=verdict.lane,
                upstream=channel.name,
                verdict=verdict,
                prompt_tokens=est_tokens // 2,
                completion_tokens=est_tokens // 2,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            return StreamingResponse(
                self._stream_sandbox_completion(
                    req_id=req_id,
                    model=target_model,
                    lane=verdict.lane,
                    channel_name=channel.name,
                    user_preview=verdict.sanitized_text or primary_target,
                ),
                media_type="text/event-stream",
                headers=resp_headers,
            )

        comp = self._build_sandbox_completion(
            req_id=req_id,
            model=target_model,
            lane=verdict.lane,
            channel_name=channel.name,
            user_preview=verdict.sanitized_text or primary_target,
        )
        if not self.config.expose_debug_headers:
            comp.pop("veriguard", None)
        usage = comp["usage"]
        await asyncio.to_thread(
            self.key_store.consume_tokens, key_id, int(usage["total_tokens"]) - est_prompt_tok
        )
        await asyncio.to_thread(
            self._log_relay_and_audit,
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            model=requested_model,
            lane=verdict.lane,
            upstream=channel.name,
            verdict=verdict,
            prompt_tokens=int(usage["prompt_tokens"]),
            completion_tokens=int(usage["completion_tokens"]),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return JSONResponse(content=comp, headers=resp_headers)

    async def _forward_streaming_upstream(
        self,
        *,
        req_id: str,
        key_id: str,
        key_label: str,
        requested_model: str,
        channel: UpstreamChannelConfig,
        upstream_url: str,
        up_headers: dict[str, str],
        forward_payload: dict[str, Any],
        verdict: ContentIsolationVerdict,
        est_prompt_tok: int,
        resp_headers: dict[str, str],
        t0: float,
    ) -> JSONResponse | StreamingResponse:
        client = self._get_http_client()
        req_timeout = httpx.Timeout(channel.timeout_seconds, connect=10.0)
        stream_payload = dict(forward_payload)
        injected_stream_opts = False
        if channel.supports_stream_options and "stream_options" not in stream_payload:
            stream_payload["stream_options"] = {"include_usage": True}
            injected_stream_opts = True

        async def _open_stream(body: dict[str, Any]) -> httpx.Response:
            req_obj = client.build_request(
                "POST", upstream_url, json=body, headers=up_headers, timeout=req_timeout
            )
            return await client.send(req_obj, stream=True)

        try:
            up_resp = await _open_stream(stream_payload)
            if up_resp.status_code in (400, 422) and injected_stream_opts:
                err_probe = (await up_resp.aread()).decode("utf-8", errors="ignore")
                await up_resp.aclose()
                if "stream_options" in err_probe.lower():
                    stream_payload.pop("stream_options", None)
                    up_resp = await _open_stream(stream_payload)
                else:
                    await asyncio.to_thread(self.key_store.consume_tokens, key_id, -est_prompt_tok)
                    try:
                        parsed_err = json.loads(err_probe)
                        if isinstance(parsed_err, dict):
                            return JSONResponse(
                                status_code=up_resp.status_code,
                                content=parsed_err,
                                headers=resp_headers,
                            )
                    except Exception:
                        pass
                    return _openai_error(
                        up_resp.status_code,
                        f"Upstream channel '{channel.name}' returned HTTP {up_resp.status_code}.",
                        err_type="upstream_error",
                        code="upstream_http_error",
                        headers=resp_headers,
                    )
        except Exception as exc:
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, -est_prompt_tok)
            logger.warning("Upstream stream connect error (%s): %s", channel.name, exc)
            return _openai_error(
                502,
                f"Upstream channel '{channel.name}' unavailable.",
                err_type="upstream_error",
                code="upstream_unavailable",
                headers=resp_headers,
            )

        if up_resp.status_code >= 400:
            err_body = await up_resp.aread()
            await up_resp.aclose()
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, -est_prompt_tok)
            err_headers = dict(resp_headers)
            if "retry-after" in up_resp.headers:
                err_headers["Retry-After"] = up_resp.headers["retry-after"]
            try:
                parsed_err = json.loads(err_body.decode("utf-8", errors="ignore"))
                if isinstance(parsed_err, dict):
                    return JSONResponse(
                        status_code=up_resp.status_code, content=parsed_err, headers=err_headers
                    )
            except Exception:
                pass
            return _openai_error(
                up_resp.status_code,
                f"Upstream channel '{channel.name}' returned HTTP {up_resp.status_code}.",
                err_type="upstream_error",
                code="upstream_http_error",
                headers=err_headers,
            )

        async def _stream_and_meter() -> AsyncIterator[bytes]:
            streamed_text_chars = 0
            reported_usage: dict[str, int] | None = None
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            buf = ""
            try:
                async for chunk in up_resp.aiter_bytes():
                    buf += decoder.decode(chunk)
                    if len(buf) > MAX_SSE_LINE_BUFFER:
                        buf = buf[-MAX_SSE_LINE_BUFFER:]
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        s = line.strip()
                        if s.startswith("data:"):
                            data_str = s[5:].lstrip()
                            if data_str and data_str != "[DONE]":
                                try:
                                    obj = json.loads(data_str)
                                    if isinstance(obj, dict):
                                        if isinstance(obj.get("usage"), dict):
                                            reported_usage = obj["usage"]
                                        for ch in obj.get("choices") or []:
                                            delta = ch.get("delta") or {}
                                            streamed_text_chars += len(
                                                str(delta.get("content") or "")
                                            )
                                except Exception:
                                    pass
                    yield chunk
                tail = decoder.decode(b"", final=True)
                if tail:
                    buf += tail
                    s = buf.strip()
                    if s.startswith("data:"):
                        data_str = s[5:].lstrip()
                        if data_str and data_str != "[DONE]":
                            try:
                                obj = json.loads(data_str)
                                if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
                                    reported_usage = obj["usage"]
                            except Exception:
                                pass
            finally:
                try:
                    await asyncio.shield(up_resp.aclose())
                except Exception:
                    pass
                if reported_usage:
                    p_t = int(reported_usage.get("prompt_tokens", est_prompt_tok))
                    c_t = int(reported_usage.get("completion_tokens", 0))
                else:
                    p_t = est_prompt_tok
                    c_t = max(1, streamed_text_chars // 3)
                try:
                    await asyncio.shield(
                        asyncio.to_thread(
                            self.key_store.consume_tokens, key_id, (p_t + c_t) - est_prompt_tok
                        )
                    )
                    await asyncio.shield(
                        asyncio.to_thread(
                            self._log_relay_and_audit,
                            req_id=req_id,
                            key_id=key_id,
                            key_label=key_label,
                            model=requested_model,
                            lane=verdict.lane,
                            upstream=channel.name,
                            verdict=verdict,
                            prompt_tokens=p_t,
                            completion_tokens=c_t,
                            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                    )
                except Exception:
                    pass

        return StreamingResponse(
            _stream_and_meter(),
            media_type="text/event-stream",
            headers=resp_headers,
        )

    async def _forward_non_streaming_upstream(
        self,
        *,
        req_id: str,
        key_id: str,
        key_label: str,
        requested_model: str,
        channel: UpstreamChannelConfig,
        upstream_url: str,
        up_headers: dict[str, str],
        forward_payload: dict[str, Any],
        verdict: ContentIsolationVerdict,
        est_prompt_tok: int,
        resp_headers: dict[str, str],
        t0: float,
    ) -> JSONResponse:
        client = self._get_http_client()
        req_timeout = httpx.Timeout(channel.timeout_seconds, connect=10.0)
        try:
            up_resp = await client.post(
                upstream_url, json=forward_payload, headers=up_headers, timeout=req_timeout
            )
        except Exception as exc:
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, -est_prompt_tok)
            logger.warning("Upstream request error (%s): %s", channel.name, exc)
            return _openai_error(
                502,
                f"Upstream channel '{channel.name}' unavailable.",
                err_type="upstream_error",
                code="upstream_unavailable",
                headers=resp_headers,
            )

        out_headers = dict(resp_headers)
        if "retry-after" in up_resp.headers:
            out_headers["Retry-After"] = up_resp.headers["retry-after"]

        try:
            data = up_resp.json()
            if not isinstance(data, dict):
                data = {"raw": data}
        except Exception:
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, -est_prompt_tok)
            return _openai_error(
                up_resp.status_code if up_resp.status_code >= 400 else 502,
                f"Upstream channel '{channel.name}' returned non-JSON HTTP {up_resp.status_code}.",
                err_type="upstream_error",
                code="upstream_non_json",
                headers=out_headers,
            )

        if up_resp.status_code >= 400:
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, -est_prompt_tok)
            await asyncio.to_thread(
                self._log_relay_and_audit,
                req_id=req_id,
                key_id=key_id,
                key_label=key_label,
                model=requested_model,
                lane=verdict.lane,
                upstream=channel.name,
                verdict=verdict,
                prompt_tokens=0,
                completion_tokens=0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                routed_lane_override="upstream_error",
            )
            return JSONResponse(status_code=up_resp.status_code, content=data, headers=out_headers)

        if self.config.redact_dlp_egress and isinstance(data.get("choices"), list):
            for ch in data["choices"]:
                if isinstance(ch, dict) and isinstance(ch.get("message"), dict):
                    msg_obj = ch["message"]
                    msg_content = msg_obj.get("content")
                    if isinstance(msg_content, str) and msg_content:
                        msg_obj["content"] = redact_sensitive(msg_content)[0]
                    if isinstance(msg_obj.get("tool_calls"), list):
                        for tc in msg_obj["tool_calls"]:
                            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                                fn_args = tc["function"].get("arguments")
                                if isinstance(fn_args, str) and fn_args:
                                    tc["function"]["arguments"] = redact_sensitive(fn_args)[0]

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        p_tok = int(usage.get("prompt_tokens", est_prompt_tok))
        c_tok = int(usage.get("completion_tokens", 0))
        await asyncio.to_thread(
            self.key_store.consume_tokens, key_id, (p_tok + c_tok) - est_prompt_tok
        )
        await asyncio.to_thread(
            self._log_relay_and_audit,
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            model=requested_model,
            lane=verdict.lane,
            upstream=channel.name,
            verdict=verdict,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return JSONResponse(status_code=up_resp.status_code, content=data, headers=out_headers)

    async def handle_chat_completions(
        self,
        request: Request,
        payload: Any,
    ) -> JSONResponse | StreamingResponse:
        """OpenAI-compatible POST /v1/chat/completions with 3-Lane Content Safety & Strike Decay."""
        t0 = time.perf_counter()
        req_id = uuid.uuid4().hex[:12]

        if not isinstance(payload, dict):
            return _openai_error(
                400,
                "Request body must be a JSON object.",
                err_type="invalid_request_error",
                code="invalid_body",
            )

        requested_model = str(
            payload.get("model")
            or self._resolve_upstream_channel(IsolationLane.PRIMARY).default_model
        )

        # 1. Authenticate key, enforce ban/model/RPM/quota limits, resolve strictness profile
        key_rec, profile_name, auth_err = await self._authenticate_chat_request(
            request, requested_model
        )
        if auth_err is not None:
            return auth_err

        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error(
                400,
                "`messages` must be a non-empty list.",
                err_type="invalid_request_error",
                code="invalid_messages",
            )

        key_id = key_rec.key_id if key_rec else "anonymous"
        key_label = key_rec.label if key_rec else "anonymous"

        # 2. Evaluate prompt payload across active content-safety & prompt-injection tiers
        verdict, primary_target, joined_all = await self._evaluate_chat_payload(
            messages=messages,
            payload=payload,
            profile_name=profile_name,
            session_id=f"relay:{key_id}",
            force_quarantine=bool(key_rec and key_rec.status == "quarantined"),
        )

        # 3. LANE = BLOCK -> Intercept locally (0 upstream bytes) & apply high-confidence strike gating
        if verdict.blocked:
            return await self._handle_blocked_completion(
                req_id=req_id,
                key_rec=key_rec,
                key_id=key_id,
                key_label=key_label,
                requested_model=requested_model,
                verdict=verdict,
                t0=t0,
            )

        # 4. LANE = PRIMARY or QUARANTINE -> Route to corresponding upstream channel
        channel = self._resolve_upstream_channel(verdict.lane)
        if requested_model in channel.model_map:
            target_model = channel.model_map[requested_model]
        elif (
            verdict.lane == IsolationLane.QUARANTINE or channel.fallback_to_default_model
        ) and channel.default_model:
            target_model = channel.default_model
        else:
            target_model = requested_model

        forward_payload = dict(payload)
        forward_payload["model"] = target_model
        if self.config.get_profile(profile_name).redact_pii_ingress:
            forward_payload["messages"] = _apply_redaction_to_messages(messages)

        is_stream = bool(payload.get("stream", False))
        resp_headers = (
            {
                "X-VeriGuard-Lane": verdict.lane.value,
                "X-VeriGuard-Upstream": channel.name,
                "X-VeriGuard-Target-Model": target_model,
                "X-VeriGuard-Risk-Score": f"{verdict.risk_score:.3f}",
                "X-VeriGuard-Guard-Ms": f"{verdict.latency_ms:.2f}",
                "X-VeriGuard-Key-Status": key_rec.status if key_rec else "anonymous",
            }
            if self.config.expose_debug_headers
            else {}
        )

        est_prompt_tok = max(8, len(joined_all or primary_target) // 3)
        if key_rec is not None:
            reserved = await asyncio.to_thread(
                self.key_store.reserve_tokens, key_rec.key_id, est_prompt_tok
            )
            if not reserved:
                return _openai_error(
                    429,
                    f"Daily token quota exceeded ({key_rec.daily_token_limit}).",
                    err_type="insufficient_quota",
                    code="daily_quota_exceeded",
                )

        use_real_http, base_url, api_key = self._resolve_upstream_credentials(channel)
        if not use_real_http:
            return await self._serve_sandbox_completion(
                req_id=req_id,
                key_id=key_id,
                key_label=key_label,
                requested_model=requested_model,
                target_model=target_model,
                channel=channel,
                verdict=verdict,
                primary_target=primary_target,
                is_stream=is_stream,
                est_prompt_tok=est_prompt_tok,
                resp_headers=resp_headers,
                t0=t0,
            )

        upstream_url = base_url.rstrip("/") + "/chat/completions"
        up_headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if is_stream:
            return await self._forward_streaming_upstream(
                req_id=req_id,
                key_id=key_id,
                key_label=key_label,
                requested_model=requested_model,
                channel=channel,
                upstream_url=upstream_url,
                up_headers=up_headers,
                forward_payload=forward_payload,
                verdict=verdict,
                est_prompt_tok=est_prompt_tok,
                resp_headers=resp_headers,
                t0=t0,
            )

        return await self._forward_non_streaming_upstream(
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            requested_model=requested_model,
            channel=channel,
            upstream_url=upstream_url,
            up_headers=up_headers,
            forward_payload=forward_payload,
            verdict=verdict,
            est_prompt_tok=est_prompt_tok,
            resp_headers=resp_headers,
            t0=t0,
        )

    def _log_relay_and_audit(
        self,
        *,
        req_id: str,
        key_id: str,
        key_label: str,
        model: str,
        lane: IsolationLane,
        upstream: str,
        verdict: ContentIsolationVerdict,
        prompt_tokens: int,
        completion_tokens: int,
        total_ms: float,
        routed_lane_override: str | None = None,
    ) -> None:
        # Always redact secrets/PII before writing previews into SQLite audit storage!
        safe_preview = redact_sensitive(verdict.sanitized_text[:400])[0][:240]
        routed_lane = routed_lane_override or ("blocked" if lane == IsolationLane.BLOCK else lane.value)
        self.key_store.record_traffic(
            RelayTrafficEvent(
                request_id=req_id,
                key_id=key_id,
                key_label=key_label,
                requested_model=model,
                routed_lane=routed_lane,
                upstream_target=upstream,
                risk_score=verdict.risk_score,
                categories=verdict.categories,
                layer_triggered=verdict.layer_triggered,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                guard_latency_ms=verdict.latency_ms,
                total_latency_ms=total_ms,
                reason=verdict.reason,
                sanitized_preview=safe_preview,
            )
        )
        self.audit_store.record_event(
            AuditEvent(
                session_id=f"relay:{key_id}",
                role=key_label,
                direction="relay_ingress",
                tool_name=f"openai:{model}",
                action=(
                    "block"
                    if lane == IsolationLane.BLOCK
                    else ("sanitize" if lane == IsolationLane.QUARANTINE else "allow")
                ),
                blocked=(lane == IsolationLane.BLOCK),
                risk_score=verdict.risk_score,
                categories=verdict.categories,
                layer_triggered=verdict.layer_triggered,
                reason=f"[{routed_lane.upper()} -> {upstream}] {verdict.reason}",
                sanitized_preview=safe_preview,
                policy_refs=verdict.policy_refs,
                latency_ms=verdict.latency_ms,
            )
        )
