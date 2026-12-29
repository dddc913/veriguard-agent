"""OpenAI & Anthropic-Compatible 3-Lane Content Isolation Relay Proxy.

Routes downstream traffic across PRIMARY, QUARANTINE, and BLOCK lanes before any upstream
bytes are transmitted, enforcing virtual-key quotas, decaying strikes, shadow rollout mode,
streaming SSE egress DLP, operational alert webhooks, and Prometheus telemetry.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import math
import os
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from veriguard.config import Settings, get_settings
from veriguard.gateway.key_store import RelayKeyRecord, RelayKeyStore, RelayTrafficEvent
from veriguard.gateway.metrics import render_prometheus_metrics
from veriguard.gateway.protocol import (
    _anthropic_error,
    _anthropic_to_inspection_inputs,
    _apply_redaction_to_messages,
    _maybe_create_l3_llm,
    _openai_error,
    _StreamingDlpRedactor,
    build_openai_sandbox_completion,
    estimate_extra_prompt_tokens,
    extract_prompt_text_from_messages,
    extract_untrusted_tool_outputs,
    format_moderation_item,
    inspect_trailing_assistant_prefill,
    stream_anthropic_sandbox_response,
    stream_openai_sandbox_completion,
)
from veriguard.gateway.upstream import (
    forward_anthropic_upstream,
    forward_openai_json,
    forward_openai_streaming,
)
from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.observability.webhooks import WebhookDispatcher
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
from veriguard.security.ssrf import is_keyless_local_base_url, is_placeholder_api_key

logger = logging.getLogger(__name__)

MAX_MODERATION_BATCH = 64
MAX_MODERATION_ITEM_CHARS = 32768
ANONYMOUS_RPM_LIMIT = 60

__all__ = [
    "RelayGateway",
    "_StreamingDlpRedactor",
    "_anthropic_error",
    "_maybe_create_l3_llm",
    "_openai_error",
    "extract_prompt_text_from_messages",
]


class RelayGateway:
    """3-lane content isolation reverse proxy & moderation sidecar for OpenAI/Anthropic APIs."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        config: RelayIsolationConfig | None = None,
        key_store: RelayKeyStore | None = None,
        audit_store: PersistentAuditStore | None = None,
        security_engine: SecurityEngine | None = None,
        webhooks: WebhookDispatcher | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if config is None:
            p = Path(self.settings.relay_policy_path)
            if p.is_file():
                self.config = RelayIsolationConfig.from_yaml(p)
            else:
                from veriguard.config import resolve_default_relay_policy_path

                pkg_p = resolve_default_relay_policy_path()
                self.config = (
                    RelayIsolationConfig.from_yaml(pkg_p) if pkg_p.is_file() else RelayIsolationConfig()
                )
        else:
            self.config = config

        self.key_store = key_store or RelayKeyStore(
            self.settings.local_db_path,
            strike_decay_hours=self.config.strike_decay_hours,
        )
        self.key_store.strike_decay_hours = self.config.strike_decay_hours
        self.audit_store = audit_store or PersistentAuditStore(self.settings.local_db_path)
        self.webhooks = webhooks or WebhookDispatcher(self.config.alerts)
        self._config_lock = threading.RLock()
        self._metrics_lock = threading.Lock()
        self._req_counters: Counter[tuple[str, str, str]] = Counter()
        self._strikes_total: int = 0
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        onnx_mode: bool | Literal["auto"] = (
            True
            if (self.config.routing.enable_onnx_l2 is True or self.settings.enable_onnx_guard)
            else ("auto" if self.config.routing.enable_onnx_l2 == "auto" else False)
        )
        eff_embed = (
            self.config.routing.enable_embed_l2
            or self.settings.enable_embedding_jailbreak_matcher
        )
        eff_l3 = self.config.routing.enable_l3_llm or self.settings.enable_l2_guard
        if security_engine is not None:
            self.security = security_engine
        else:
            self.security = SecurityEngine(
                settings=self.settings,
                llm_client=_maybe_create_l3_llm(self.settings, eff_l3),
                enable_onnx=onnx_mode,
                enable_embedding_matcher=eff_embed,
                enable_l3_llm=eff_l3,
                corpus_paths=list(self.config.routing.corpus_paths) or None,
                block_threshold=self.config.routing.block_threshold,
                fail_mode=self.config.routing.fail_mode,
                session_db_path=str(self.audit_store.db_path),
            )
        self.isolation = ContentIsolationEngine(config=self.config, security_engine=self.security)
        self._http_client: httpx.AsyncClient | None = None
        self._apply_env_upstream_overrides()
        self._log_active_guard_layers()

    def _log_active_guard_layers(self) -> None:
        onnx_ready = bool(self.security.onnx and self.security.onnx.is_available)
        embed_ready = self.security.embed_matcher is not None
        layers = ["L0(De-obfuscation)", "L1(Rules/DLP)"]
        if onnx_ready:
            layers.append("L2(Local ONNX DeBERTa-v3)")
        if embed_ready:
            layers.append("L2(Corpus Retrieval)")
        if self.isolation.safety_classifier.enabled:
            layers.append(f"SAFETY({self.isolation.safety_classifier.config.provider})")
        if self.security.enable_l3_llm and self.security.llm_client is not None:
            layers.append("L3(Semantic LLM)")
        logger.info("VeriGuard Relay active guard layers: %s", " + ".join(layers))
        if not onnx_ready and not embed_ready and not self.isolation.safety_classifier.enabled:
            logger.info(
                "Note: Running rule-only L0+L1 mode. Run `veriguard download-onnx` for local prompt-injection "
                "detection, enable `routing.enable_embed_l2` for semantic corpus retrieval, or set "
                "SAFETY_CLASSIFIER_PROVIDER=openai_moderation|ollama_llama_guard for harmful-content moderation."
            )

    def _apply_env_upstream_overrides(self) -> None:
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
        pending = list(self._bg_tasks)
        if pending:
            await asyncio.wait(pending, timeout=2.0)
        await self.webhooks.aclose()
        self.isolation.close()
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()
            self._http_client = None

    def reload_config(self, new_cfg: RelayIsolationConfig) -> None:
        with self._config_lock:
            old_iso = self.isolation
            self.config = new_cfg
            self.key_store.strike_decay_hours = new_cfg.strike_decay_hours
            self._apply_env_upstream_overrides()
            onnx_mode: bool | Literal["auto"] = (
                True
                if (new_cfg.routing.enable_onnx_l2 is True or self.settings.enable_onnx_guard)
                else ("auto" if new_cfg.routing.enable_onnx_l2 == "auto" else False)
            )
            eff_onnx = bool(onnx_mode in (True, "auto"))
            eff_embed = (
                new_cfg.routing.enable_embed_l2
                or self.settings.enable_embedding_jailbreak_matcher
            )
            eff_l3 = new_cfg.routing.enable_l3_llm or self.settings.enable_l2_guard
            new_corpus_paths = list(new_cfg.routing.corpus_paths) or None
            if (
                eff_onnx != self.security.enable_onnx
                or (onnx_mode is True) != self.security.onnx_explicit
                or eff_embed != self.security.enable_embedding_matcher
                or eff_l3 != self.security.enable_l3_llm
                or new_corpus_paths != self.security.corpus_paths
                or new_cfg.routing.block_threshold != self.security.block_threshold
                or new_cfg.routing.fail_mode != self.security.fail_mode
            ):
                self.security = SecurityEngine(
                    settings=self.settings,
                    llm_client=_maybe_create_l3_llm(self.settings, eff_l3),
                    enable_onnx=onnx_mode,
                    enable_embedding_matcher=eff_embed,
                    enable_l3_llm=eff_l3,
                    corpus_paths=new_corpus_paths,
                    block_threshold=new_cfg.routing.block_threshold,
                    fail_mode=new_cfg.routing.fail_mode,
                    session_tracker=self.security.session_tracker,
                )
            new_iso = ContentIsolationEngine(config=new_cfg, security_engine=self.security)
            self.isolation = new_iso
            self.webhooks.update_targets(new_cfg.alerts)
        if old_iso is not new_iso:
            try:
                old_iso.close()
            except Exception as exc:
                logger.debug("Ignoring error closing retired ContentIsolationEngine: %s", exc)

    def _inc_req_counter(self, lane_lbl: str, mode_lbl: str, endpoint: str) -> None:
        with self._metrics_lock:
            self._req_counters[(lane_lbl, mode_lbl, endpoint)] += 1

    def _is_shadow_mode(self, key_rec: RelayKeyRecord | None) -> bool:
        if key_rec is not None and key_rec.mode in ("enforce", "shadow"):
            return key_rec.mode == "shadow"
        return self.config.mode == "shadow"

    def render_prometheus_metrics(self, *, hitl_pending: int = 0) -> str:
        with self._metrics_lock:
            counters_snap: Counter[tuple[str, str, str]] = Counter(self._req_counters)
            strikes_snap = self._strikes_total
        return render_prometheus_metrics(
            req_counters=counters_snap,
            strikes_total=strikes_snap,
            key_store=self.key_store,
            audit_store=self.audit_store,
            webhooks=self.webhooks,
            hitl_pending=hitl_pending,
        )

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
            if self.settings.llm_provider != "openai_compatible" or not base_url:
                return False, "", ""
            if is_placeholder_api_key(env_key):
                if is_keyless_local_base_url(base_url):
                    return True, base_url, "EMPTY"
                return False, "", ""
            return True, base_url, env_key

        if not base_url:
            return False, "", ""
        resolved_key = "EMPTY" if is_placeholder_api_key(env_key) else env_key
        return True, base_url, resolved_key

    def get_primary_default_model(self) -> str:
        ch = self._resolve_upstream_channel(IsolationLane.PRIMARY)
        if ch.default_model.strip():
            return ch.default_model.strip()
        if self.settings.small_model.strip():
            return self.settings.small_model.strip()
        return "gpt-4o-mini"

    def list_models_response(self) -> dict[str, Any]:
        now = int(time.time())
        models = []
        seen: set[str] = set()
        for lane_key, ch in self.config.upstreams.items():
            candidates = [ch.default_model, *ch.model_map.keys()]
            if lane_key == "primary":
                candidates.extend([self.settings.small_model, self.settings.strong_model])
            for m in candidates:
                if m and m not in seen:
                    seen.add(m)
                    models.append(
                        {"id": m, "object": "model", "created": now, "owned_by": f"veriguard-{lane_key}"}
                    )
        return {"object": "list", "data": models}

    def _resolve_target_model_and_headers(
        self,
        *,
        requested_model: str,
        effective_lane: IsolationLane,
        verdict: ContentIsolationVerdict,
        key_rec: RelayKeyRecord | None,
        is_shadow: bool,
    ) -> tuple[UpstreamChannelConfig, str, dict[str, str]]:
        channel = self._resolve_upstream_channel(effective_lane)
        if requested_model in channel.model_map:
            target_model = channel.model_map[requested_model]
        elif (
            effective_lane == IsolationLane.QUARANTINE or channel.fallback_to_default_model
        ) and channel.default_model:
            target_model = channel.default_model
        else:
            target_model = requested_model

        mode_lbl = "shadow" if is_shadow else "enforce"
        resp_headers = (
            {
                "X-VeriGuard-Lane": effective_lane.value,
                "X-VeriGuard-Mode": mode_lbl,
                "X-VeriGuard-Upstream": channel.name,
                "X-VeriGuard-Target-Model": target_model,
                "X-VeriGuard-Risk-Score": f"{verdict.risk_score:.3f}",
                "X-VeriGuard-Guard-Ms": f"{verdict.latency_ms:.2f}",
                "X-VeriGuard-Key-Status": key_rec.status if key_rec else "anonymous",
                **(
                    {
                        "X-VeriGuard-Shadow-Lane": (
                            "blocked" if verdict.lane == IsolationLane.BLOCK else verdict.lane.value
                        )
                    }
                    if is_shadow
                    else {}
                ),
            }
            if self.config.expose_debug_headers
            else {}
        )
        return channel, target_model, resp_headers

    async def handle_moderations(
        self,
        payload: Any,
        *,
        request: Request | None = None,
        profile_override: str | None = None,
        expected_admin_token: str = "",
    ) -> JSONResponse | dict[str, Any]:
        """OpenAI-compatible POST /v1/moderations sidecar endpoint for One-API / New-API / LiteLLM."""
        if request is not None:
            auth_err = await self._authenticate_moderation_request(request, expected_admin_token)
            if auth_err is not None:
                return auth_err

        if not isinstance(payload, dict):
            return _openai_error(400, "Request body must be a JSON object.", err_type="invalid_request_error", code="invalid_body")
        raw_input = payload.get("input")
        if raw_input is None:
            return _openai_error(400, "`input` is required and must be a string or list of strings.", err_type="invalid_request_error", code="invalid_input")
        if isinstance(raw_input, str):
            inputs = [raw_input]
        elif isinstance(raw_input, list) and all(isinstance(x, str) for x in raw_input):
            if len(raw_input) > MAX_MODERATION_BATCH:
                return _openai_error(400, f"Batch size {len(raw_input)} exceeds maximum allowed ({MAX_MODERATION_BATCH}).", err_type="invalid_request_error", code="batch_too_large")
            inputs = raw_input
        else:
            return _openai_error(400, "`input` must be a string or a list of strings.", err_type="invalid_request_error", code="invalid_input")

        for item in inputs:
            if len(item) > MAX_MODERATION_ITEM_CHARS:
                return _openai_error(413, f"Moderation input item length ({len(item)}) exceeds max ({MAX_MODERATION_ITEM_CHARS} chars).", err_type="invalid_request_error", code="input_too_large")

        profile = profile_override or payload.get("profile") or self.config.default_profile
        results: list[dict[str, Any]] = []
        for text in inputs:
            verdict = await asyncio.to_thread(self.isolation.evaluate, text, profile_name=profile)
            results.append(format_moderation_item(verdict))

        return {
            "id": f"modr-{uuid.uuid4().hex[:12]}",
            "model": f"veriguard-isolation-v3:{profile}",
            "results": results,
        }

    async def _authenticate_moderation_request(
        self, request: Request, expected_admin_token: str
    ) -> JSONResponse | None:
        client_ip = request.client.host if request.client else "local"
        raw_key = self._extract_bearer(request)
        admin_hdr = (request.headers.get("x-veriguard-admin-token") or "").strip()
        admin_candidate = admin_hdr or raw_key
        if expected_admin_token and admin_candidate and hmac.compare_digest(admin_candidate, expected_admin_token):
            return None

        enforce_key = self.config.require_api_key or (await asyncio.to_thread(self.key_store.count_keys) > 0)
        key_rec: RelayKeyRecord | None = None
        if raw_key:
            key_rec = await asyncio.to_thread(self.key_store.authenticate, raw_key)
            if key_rec is None and (enforce_key or raw_key.startswith("vg-")):
                # Rate-limit invalid Bearer guesses to prevent unlogged admin-token brute force
                if not self.key_store.check_rpm(f"mod-auth-fail:{client_ip}", 10):
                    return _openai_error(
                        429,
                        "Too many failed authentication attempts on /v1/moderations.",
                        err_type="rate_limit_error",
                        code="rate_limit_exceeded",
                    )
                return _openai_error(401, "Invalid VeriGuard API key for /v1/moderations.", err_type="authentication_error", code="invalid_api_key")
        elif enforce_key:
            return _openai_error(401, "Missing Authorization: Bearer vg-... API key for /v1/moderations.", err_type="authentication_error", code="missing_api_key")

        if key_rec is not None:
            if key_rec.is_expired():
                return _openai_error(
                    401,
                    f"API Key '{key_rec.label}' expired at {key_rec.expires_at}.",
                    err_type="authentication_error",
                    code="api_key_expired",
                )
            if key_rec.status == "banned":
                return _openai_error(403, f"API Key '{key_rec.label}' is banned.", err_type="access_denied", code="veriguard_key_auto_banned")
            if not self.key_store.check_rpm(f"mod:{key_rec.key_id}", key_rec.rpm_limit):
                return _openai_error(429, f"Moderation rate limit exceeded ({key_rec.rpm_limit} RPM).", err_type="rate_limit_error", code="rate_limit_exceeded")
        else:
            if not self.key_store.check_rpm(f"mod-anon:{client_ip}", ANONYMOUS_RPM_LIMIT):
                return _openai_error(429, f"Anonymous moderation rate limit exceeded ({ANONYMOUS_RPM_LIMIT} RPM).", err_type="rate_limit_error", code="rate_limit_exceeded")
        return None

    @staticmethod
    def _protocol_error(
        protocol: Literal["openai", "anthropic"],
        status_code: int,
        message: str,
        *,
        err_type: str,
        code: str,
        headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        if protocol == "anthropic":
            anth_type = {
                401: "authentication_error",
                403: "permission_error",
                429: "rate_limit_error",
            }.get(status_code, "invalid_request_error")
            return _anthropic_error(status_code, message, err_type=anth_type, headers=headers)
        return _openai_error(status_code, message, err_type=err_type, code=code, headers=headers)

    async def _authenticate_chat_request(
        self,
        request: Request,
        requested_model: str,
        *,
        protocol: Literal["openai", "anthropic"] = "openai",
    ) -> tuple[RelayKeyRecord | None, str, JSONResponse | None]:
        raw_key = self._extract_bearer(request)
        enforce_key = self.config.require_api_key or (await asyncio.to_thread(self.key_store.count_keys) > 0)
        key_rec: RelayKeyRecord | None = None
        if raw_key:
            key_rec = await asyncio.to_thread(self.key_store.authenticate, raw_key)
            if key_rec is None and (enforce_key or raw_key.startswith("vg-")):
                return None, self.config.default_profile, self._protocol_error(
                    protocol, 401, "Invalid VeriGuard relay API key.", err_type="authentication_error", code="invalid_api_key"
                )
        elif enforce_key:
            return None, self.config.default_profile, self._protocol_error(
                protocol, 401, "Missing Authorization: Bearer vg-... API key.", err_type="authentication_error", code="missing_api_key"
            )

        base_profile = key_rec.profile if key_rec else self.config.default_profile
        req_hdr_profile = (request.headers.get("x-veriguard-profile") or "").strip().lower()
        if req_hdr_profile in self.config.profiles and profile_strictness_rank(
            self.config.get_profile(req_hdr_profile)
        ) > profile_strictness_rank(self.config.get_profile(base_profile)):
            profile_name = req_hdr_profile
        else:
            profile_name = base_profile

        if key_rec is not None:
            if key_rec.is_expired():
                return key_rec, profile_name, self._protocol_error(
                    protocol,
                    401,
                    f"API Key '{key_rec.label}' expired at {key_rec.expires_at}.",
                    err_type="authentication_error",
                    code="api_key_expired",
                )
            if key_rec.status == "banned":
                return (
                    key_rec,
                    profile_name,
                    self._protocol_error(
                        protocol,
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
            if key_rec.allowed_models and not key_rec.is_model_allowed(requested_model):
                return key_rec, profile_name, self._protocol_error(
                    protocol,
                    403,
                    f"Model '{requested_model}' is not in allowed_models for key '{key_rec.label}'.",
                    err_type="permission_error",
                    code="model_not_allowed",
                )
            if not self.key_store.check_rpm(key_rec.key_id, key_rec.rpm_limit):
                return key_rec, profile_name, self._protocol_error(
                    protocol,
                    429,
                    f"Rate limit exceeded ({key_rec.rpm_limit} RPM) for key '{key_rec.label}'.",
                    err_type="rate_limit_error",
                    code="rate_limit_exceeded",
                )
            if key_rec.daily_tokens_used >= key_rec.daily_token_limit:
                return key_rec, profile_name, self._protocol_error(
                    protocol,
                    429,
                    f"Daily token quota exceeded ({key_rec.daily_tokens_used}/{key_rec.daily_token_limit}).",
                    err_type="insufficient_quota",
                    code="daily_quota_exceeded",
                )
        else:
            client_ip = request.client.host if request.client else "local"
            if not self.key_store.check_rpm(f"chat-anon:{client_ip}", ANONYMOUS_RPM_LIMIT):
                return None, profile_name, self._protocol_error(
                    protocol,
                    429,
                    f"Anonymous rate limit exceeded ({ANONYMOUS_RPM_LIMIT} RPM).",
                    err_type="rate_limit_error",
                    code="rate_limit_exceeded",
                )

        return key_rec, profile_name, None

    def _resolve_session_id(
        self,
        *,
        key_rec: RelayKeyRecord | None,
        client_ip: str,
        payload: dict[str, Any],
    ) -> str:
        base = f"relay:{key_rec.key_id}" if key_rec else f"relay:anon:{client_ip}"
        if self.config.trust_client_user_id:
            raw_user = payload.get("user")
            if not raw_user and isinstance(payload.get("metadata"), dict):
                raw_user = payload["metadata"].get("user_id")
            if isinstance(raw_user, str) and raw_user.strip():
                uhash = hashlib.sha256(raw_user.strip().encode("utf-8")).hexdigest()[:16]
                return f"{base}:u:{uhash}"
        return base

    async def _evaluate_chat_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        payload: dict[str, Any],
        profile_name: str,
        session_id: str,
        force_quarantine: bool,
    ) -> tuple[ContentIsolationVerdict, str, str]:
        latest_user, joined_non_system, compact_non_system, system_text, tool_schema_text = (
            extract_prompt_text_from_messages(messages, payload)
        )
        untrusted_tool_outputs, _ = extract_untrusted_tool_outputs(messages)
        joined_all = " ".join(p for p in (system_text, joined_non_system) if p)
        primary_target = latest_user or joined_non_system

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

        _lane_rank = {
            IsolationLane.PRIMARY: 0,
            IsolationLane.QUARANTINE: 1,
            IsolationLane.BLOCK: 2,
        }

        def _is_stricter(cand: ContentIsolationVerdict, curr: ContentIsolationVerdict) -> bool:
            return (_lane_rank[cand.lane], cand.risk_score) > (_lane_rank[curr.lane], curr.risk_score)

        if not verdict.blocked and joined_non_system and joined_non_system != primary_target:
            split_v = await asyncio.to_thread(
                self.isolation.evaluate,
                joined_non_system,
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=True,
            )
            if _is_stricter(split_v, verdict):
                verdict = split_v

        if (
            not verdict.blocked
            and compact_non_system
            and compact_non_system != joined_non_system
        ):
            compact_v = await asyncio.to_thread(
                self.isolation.evaluate,
                compact_non_system[:65536],
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=False,
            )
            if _is_stricter(compact_v, verdict):
                verdict = compact_v

        if not verdict.blocked and system_text:
            compact_sys = " ".join(system_text.splitlines())
            for sys_target in dict.fromkeys((joined_all, compact_sys)):
                if not sys_target:
                    continue
                sys_v = await asyncio.to_thread(
                    self.isolation.evaluate,
                    sys_target,
                    profile_name=profile_name,
                    session_id=None,
                    force_quarantine_user=force_quarantine,
                    use_neural=True,
                    use_onnx=False,
                )
                if _is_stricter(sys_v, verdict):
                    verdict = sys_v
                    if verdict.blocked:
                        break

        if not verdict.blocked and tool_schema_text:
            tool_v = await asyncio.to_thread(
                self.isolation.evaluate,
                tool_schema_text,
                profile_name=profile_name,
                session_id=None,
                force_quarantine_user=force_quarantine,
                use_neural=True,
            )
            if _is_stricter(tool_v, verdict):
                verdict = tool_v

        # Dedicated EGRESS-direction audit on untrusted `role=tool` / `tool_result` blocks so indirect
        # prompt injections (MCP-POISON-01, EXFIL-MDIMG-01, XML breakouts) are caught without history dilution
        # and WITHOUT burning permanent strikes on developers reading poisoned external pages/issues.
        if not verdict.blocked and untrusted_tool_outputs:
            prof = self.config.get_profile(profile_name)
            for tool_lbl, tool_txt in untrusted_tool_outputs[:64]:
                eg_v = await asyncio.to_thread(
                    self.security.inspect_egress,
                    tool_txt,
                    tool_name=tool_lbl,
                    mode="block",
                    redact_dlp=False,
                )
                if eg_v.risk_score >= prof.quarantine_threshold and eg_v.categories:
                    eg_cats = list(eg_v.categories)
                    should_block_tool = eg_v.risk_score >= prof.block_threshold and (
                        not prof.blocked_categories
                        or any(c in prof.blocked_categories for c in eg_cats)
                    )
                    eg_lane = IsolationLane.BLOCK if should_block_tool else IsolationLane.QUARANTINE
                    if (_lane_rank[eg_lane], eg_v.risk_score) > (
                        _lane_rank[verdict.lane],
                        verdict.risk_score,
                    ):
                        merged_cats = list(dict.fromkeys([*verdict.categories, *eg_cats]))
                        cat_scores = dict(verdict.category_scores)
                        for c in eg_cats:
                            cat_scores[c] = max(cat_scores.get(c, 0.0), eg_v.risk_score)
                        verdict = verdict.model_copy(
                            update={
                                "lane": eg_lane,
                                "flagged": True,
                                "blocked": should_block_tool,
                                "quarantined": eg_lane == IsolationLane.QUARANTINE,
                                "strike_worthy": False,
                                "risk_score": round(max(verdict.risk_score, eg_v.risk_score), 4),
                                "categories": merged_cats,
                                "category_scores": cat_scores,
                                "layer_triggered": f"TOOL_RESULT_{eg_v.layer_triggered}",
                                "reason": (
                                    f"检测到不可信工具返回块 '{tool_lbl}' 携带间接提示词注入"
                                    f"（{', '.join(eg_cats)}，风险分 {eg_v.risk_score:.2f}，不计用户违规扣分）"
                                ),
                                "policy_refs": list(
                                    dict.fromkeys([*verdict.policy_refs, *eg_v.policy_refs, "OWASP-MCP03"])
                                ),
                            }
                        )
                        if verdict.blocked:
                            break

        # Structural check for trailing `assistant` prefill / NoAss / CoT-prefill hijacking
        if not verdict.blocked:
            prefill_hit = inspect_trailing_assistant_prefill(messages)
            if prefill_hit is not None:
                pf_score, pf_cat, pf_reason = prefill_hit
                # Respect operator allowlist if matched rule exempts all or specifically exempts this prefill category
                exempted = False
                if verdict.allowlist_matched:
                    matched_ids = set(verdict.allowlist_matched)
                    for arule in self.config.allowlist:
                        if arule.rule_id in matched_ids and (
                            not arule.categories or pf_cat in arule.categories
                        ):
                            exempted = True
                            break
                if not exempted:
                    prof = self.config.get_profile(profile_name)
                    should_block = (
                        not prof.blocked_categories or pf_cat in prof.blocked_categories
                    ) and pf_score >= prof.block_threshold
                    pf_lane = IsolationLane.BLOCK if should_block else IsolationLane.QUARANTINE
                    if (_lane_rank[pf_lane], pf_score) > (_lane_rank[verdict.lane], verdict.risk_score):
                        cats = list(dict.fromkeys([*verdict.categories, pf_cat]))
                        cat_scores = dict(verdict.category_scores)
                        cat_scores[pf_cat] = max(cat_scores.get(pf_cat, 0.0), pf_score)
                        verdict = verdict.model_copy(
                            update={
                                "lane": pf_lane,
                                "flagged": True,
                                "blocked": should_block,
                                "quarantined": pf_lane == IsolationLane.QUARANTINE,
                                "strike_worthy": should_block and pf_score >= 0.85,
                                "risk_score": round(max(verdict.risk_score, pf_score), 4),
                                "categories": cats,
                                "category_scores": cat_scores,
                                "layer_triggered": "PREFILL_GUARD",
                                "reason": pf_reason,
                                "policy_refs": list(dict.fromkeys([*verdict.policy_refs, "OWASP-LLM01"])),
                            }
                        )
                        if session_id:
                            await asyncio.to_thread(
                                self.security.session_tracker.record_and_assess,
                                session_id,
                                pf_reason,
                                pf_score,
                                [pf_cat],
                            )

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
        protocol: str = "openai",
    ) -> JSONResponse:
        prev_status = key_rec.status if key_rec else "anonymous"
        if key_rec is not None and verdict.strike_worthy:
            updated_key = await asyncio.to_thread(
                self.key_store.record_strike, key_rec.key_id, verdict.reason
            )
            strike_recorded = True
            with self._metrics_lock:
                self._strikes_total += 1
        else:
            updated_key = key_rec
            strike_recorded = False

        key_status = updated_key.status if updated_key else "anonymous"
        strikes = updated_key.strikes if updated_key else 0
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ep_label = "messages" if protocol == "anthropic" else "chat_completions"
        self._inc_req_counter("blocked", "enforce", ep_label)

        if updated_key is not None and updated_key.status != prev_status:
            if updated_key.status == "banned":
                self.webhooks.emit(
                    "key_banned",
                    f"Virtual key '{key_label}' auto-banned ({strikes} strikes)",
                    {
                        "key_id": key_id,
                        "label": key_label,
                        "strikes": strikes,
                        "model": requested_model,
                        "categories": ", ".join(verdict.categories),
                        "reason": verdict.reason[:180],
                    },
                )
            elif updated_key.status == "quarantined":
                self.webhooks.emit(
                    "key_quarantined",
                    f"Virtual key '{key_label}' moved to quarantine ({strikes} strikes)",
                    {
                        "key_id": key_id,
                        "label": key_label,
                        "strikes": strikes,
                        "model": requested_model,
                        "categories": ", ".join(verdict.categories),
                    },
                )
        self.webhooks.emit(
            "relay_block",
            f"Blocked request on {ep_label} ({key_label})",
            {
                "request_id": req_id,
                "key_label": key_label,
                "model": requested_model,
                "risk_score": verdict.risk_score,
                "layer": verdict.layer_triggered,
                "categories": ", ".join(verdict.categories),
            },
        )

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
            protocol=protocol,
        )
        block_headers = (
            {
                "X-VeriGuard-Lane": "blocked",
                "X-VeriGuard-Mode": "enforce",
                "X-VeriGuard-Risk-Score": f"{verdict.risk_score:.3f}",
                "X-VeriGuard-Layer": verdict.layer_triggered,
                "X-VeriGuard-Strikes": str(strikes),
                "X-VeriGuard-Strike-Recorded": "true" if strike_recorded else "false",
                "X-VeriGuard-Key-Status": key_status,
            }
            if self.config.expose_debug_headers
            else {"X-VeriGuard-Lane": "blocked"}
        )
        extra_meta = (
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
        )
        if protocol == "anthropic":
            return _anthropic_error(
                400,
                f"[VeriGuard Content Isolation] {verdict.reason}",
                err_type="invalid_request_error",
                headers=block_headers,
                extra=extra_meta,
            )
        return _openai_error(
            400,
            f"[VeriGuard Content Isolation] {verdict.reason}",
            err_type="content_policy_violation",
            code="veriguard_content_isolated",
            headers=block_headers,
            extra=extra_meta,
        )

    async def handle_chat_completions(
        self,
        request: Request,
        payload: Any,
    ) -> JSONResponse | StreamingResponse:
        """OpenAI-compatible POST /v1/chat/completions with 3-Lane Content Safety & Strike Decay."""
        t0 = time.perf_counter()
        req_id = uuid.uuid4().hex[:12]

        if not isinstance(payload, dict):
            return _openai_error(400, "Request body must be a JSON object.", err_type="invalid_request_error", code="invalid_body")
        requested_model = str(payload.get("model") or self.get_primary_default_model())

        key_rec, profile_name, auth_err = await self._authenticate_chat_request(request, requested_model)
        if auth_err is not None:
            return auth_err

        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error(400, "`messages` must be a non-empty list.", err_type="invalid_request_error", code="invalid_messages")

        key_id = key_rec.key_id if key_rec else "anonymous"
        key_label = key_rec.label if key_rec else "anonymous"
        client_ip = request.client.host if request.client else "local"
        sess_id = self._resolve_session_id(key_rec=key_rec, client_ip=client_ip, payload=payload)
        is_shadow = self._is_shadow_mode(key_rec)
        mode_lbl = "shadow" if is_shadow else "enforce"

        verdict, primary_target, joined_all = await self._evaluate_chat_payload(
            messages=messages,
            payload=payload,
            profile_name=profile_name,
            session_id=sess_id,
            force_quarantine=(False if is_shadow else bool(key_rec and key_rec.status == "quarantined")),
        )
        if verdict.blocked and not is_shadow:
            return await self._handle_blocked_completion(
                req_id=req_id,
                key_rec=key_rec,
                key_id=key_id,
                key_label=key_label,
                requested_model=requested_model,
                verdict=verdict,
                t0=t0,
                protocol="openai",
            )

        effective_lane = IsolationLane.PRIMARY if is_shadow else verdict.lane
        routed_lane_override = (
            f"shadow_{'blocked' if verdict.lane == IsolationLane.BLOCK else verdict.lane.value}"
            if is_shadow and verdict.lane != IsolationLane.PRIMARY
            else None
        )
        self._inc_req_counter(routed_lane_override or effective_lane.value, mode_lbl, "chat_completions")

        channel, target_model, resp_headers = self._resolve_target_model_and_headers(
            requested_model=requested_model,
            effective_lane=effective_lane,
            verdict=verdict,
            key_rec=key_rec,
            is_shadow=is_shadow,
        )

        forward_payload = dict(payload)
        forward_payload["model"] = target_model
        if self.config.get_profile(profile_name).redact_pii_ingress:
            forward_payload["messages"] = _apply_redaction_to_messages(messages)

        is_stream = bool(payload.get("stream", False))
        extra_prompt_tok = estimate_extra_prompt_tokens(messages, payload)
        est_prompt_tok = max(8, len(joined_all or primary_target) // 3 + extra_prompt_tok)
        if key_rec is not None:
            reserved = await asyncio.to_thread(self.key_store.reserve_tokens, key_rec.key_id, est_prompt_tok)
            if not reserved:
                return _openai_error(429, f"Daily token quota exceeded ({key_rec.daily_token_limit}).", err_type="insufficient_quota", code="daily_quota_exceeded")

        use_real_http, base_url, api_key = self._resolve_upstream_credentials(channel)
        if not use_real_http:
            return await self._serve_openai_sandbox(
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
                routed_lane_override=routed_lane_override,
            )

        upstream_url = base_url.rstrip("/") + "/chat/completions"
        up_headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if is_stream:
            return await forward_openai_streaming(
                client=self._get_http_client(),
                key_store=self.key_store,
                bg_tasks=self._bg_tasks,
                log_fn=self._log_relay_and_audit,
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
                redact_stream=self.config.redact_dlp_egress,
                routed_lane_override=routed_lane_override,
            )
        return await forward_openai_json(
            client=self._get_http_client(),
            key_store=self.key_store,
            log_fn=self._log_relay_and_audit,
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
            redact_egress=self.config.redact_dlp_egress,
            routed_lane_override=routed_lane_override,
        )

    async def _serve_openai_sandbox(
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
        routed_lane_override: str | None = None,
    ) -> JSONResponse | StreamingResponse:
        sandbox_lane = IsolationLane.PRIMARY if routed_lane_override else verdict.lane
        if is_stream:
            est_tokens = max(24, len(primary_target) // 2 + 30)
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, est_tokens - est_prompt_tok)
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
                routed_lane_override=routed_lane_override,
                protocol="openai",
            )
            return StreamingResponse(
                stream_openai_sandbox_completion(
                    req_id=req_id,
                    model=target_model,
                    lane=sandbox_lane,
                    channel_name=channel.name,
                    user_preview=verdict.sanitized_text or primary_target,
                ),
                media_type="text/event-stream",
                headers=resp_headers,
            )

        comp = build_openai_sandbox_completion(
            req_id=req_id,
            model=target_model,
            lane=sandbox_lane,
            channel_name=channel.name,
            user_preview=verdict.sanitized_text or primary_target,
        )
        if not self.config.expose_debug_headers:
            comp.pop("veriguard", None)
        usage = comp["usage"]
        await asyncio.to_thread(self.key_store.consume_tokens, key_id, int(usage["total_tokens"]) - est_prompt_tok)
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
            routed_lane_override=routed_lane_override,
        )
        return JSONResponse(content=comp, headers=resp_headers)

    async def handle_anthropic_messages(
        self,
        request: Request,
        payload: Any,
    ) -> JSONResponse | StreamingResponse:
        """Anthropic-compatible POST /v1/messages with 3-Lane Safety & Shadow Mode."""
        t0 = time.perf_counter()
        req_id = uuid.uuid4().hex[:12]

        if not isinstance(payload, dict):
            return _anthropic_error(400, "Request body must be a JSON object.")
        raw_msgs = payload.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return _anthropic_error(400, "`messages` must be a non-empty list.")

        requested_model = str(payload.get("model") or self.get_primary_default_model())
        key_rec, profile_name, auth_err = await self._authenticate_chat_request(
            request, requested_model, protocol="anthropic"
        )
        if auth_err is not None:
            return auth_err

        key_id = key_rec.key_id if key_rec else "anonymous"
        key_label = key_rec.label if key_rec else "anonymous"
        client_ip = request.client.host if request.client else "local"
        sess_id = self._resolve_session_id(key_rec=key_rec, client_ip=client_ip, payload=payload)
        is_shadow = self._is_shadow_mode(key_rec)
        mode_lbl = "shadow" if is_shadow else "enforce"

        norm_msgs, norm_payload = _anthropic_to_inspection_inputs(payload)
        verdict, primary_target, joined_all = await self._evaluate_chat_payload(
            messages=norm_msgs,
            payload=norm_payload,
            profile_name=profile_name,
            session_id=sess_id,
            force_quarantine=(False if is_shadow else bool(key_rec and key_rec.status == "quarantined")),
        )
        if verdict.blocked and not is_shadow:
            return await self._handle_blocked_completion(
                req_id=req_id,
                key_rec=key_rec,
                key_id=key_id,
                key_label=key_label,
                requested_model=requested_model,
                verdict=verdict,
                t0=t0,
                protocol="anthropic",
            )

        effective_lane = IsolationLane.PRIMARY if is_shadow else verdict.lane
        routed_lane_override = (
            f"shadow_{'blocked' if verdict.lane == IsolationLane.BLOCK else verdict.lane.value}"
            if is_shadow and verdict.lane != IsolationLane.PRIMARY
            else None
        )
        self._inc_req_counter(routed_lane_override or effective_lane.value, mode_lbl, "messages")

        channel, target_model, resp_headers = self._resolve_target_model_and_headers(
            requested_model=requested_model,
            effective_lane=effective_lane,
            verdict=verdict,
            key_rec=key_rec,
            is_shadow=is_shadow,
        )

        is_stream = bool(payload.get("stream", False))
        extra_prompt_tok = estimate_extra_prompt_tokens(norm_msgs, norm_payload)
        est_prompt_tok = max(8, len(joined_all or primary_target) // 3 + extra_prompt_tok)
        if key_rec is not None:
            reserved = await asyncio.to_thread(self.key_store.reserve_tokens, key_rec.key_id, est_prompt_tok)
            if not reserved:
                return _anthropic_error(429, f"Daily token quota exceeded ({key_rec.daily_token_limit}).", err_type="rate_limit_error")

        use_real_http, base_url, api_key = self._resolve_upstream_credentials(channel)
        if not use_real_http:
            reply_text = (
                f"[VeriGuard Anthropic Sandbox | lane={effective_lane.value} | upstream={channel.name}] "
                f"Safely processed message ({len(primary_target)} chars)."
            )
            in_tok = max(8, len(primary_target) // 3)
            out_tok = max(12, len(reply_text) // 3)
            await asyncio.to_thread(self.key_store.consume_tokens, key_id, (in_tok + out_tok) - est_prompt_tok)
            await asyncio.to_thread(
                self._log_relay_and_audit,
                req_id=req_id,
                key_id=key_id,
                key_label=key_label,
                model=requested_model,
                lane=verdict.lane,
                upstream=channel.name,
                verdict=verdict,
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                routed_lane_override=routed_lane_override,
                protocol="anthropic",
            )
            if is_stream:
                return StreamingResponse(
                    stream_anthropic_sandbox_response(
                        req_id=req_id, target_model=target_model, reply_text=reply_text, in_tok=in_tok, out_tok=out_tok
                    ),
                    media_type="text/event-stream",
                    headers=resp_headers,
                )
            return JSONResponse(
                content={
                    "id": f"msg_{req_id}",
                    "type": "message",
                    "role": "assistant",
                    "model": target_model,
                    "content": [{"type": "text", "text": reply_text}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
                },
                headers=resp_headers,
            )

        forward_payload = dict(payload)
        forward_payload["model"] = target_model
        if self.config.get_profile(profile_name).redact_pii_ingress:
            forward_payload["messages"] = _apply_redaction_to_messages(raw_msgs)
        up_headers = {
            "x-api-key": api_key,
            "anthropic-version": request.headers.get("anthropic-version", "2023-06-01"),
            "Content-Type": "application/json",
        }
        return await forward_anthropic_upstream(
            client=self._get_http_client(),
            key_store=self.key_store,
            bg_tasks=self._bg_tasks,
            log_fn=self._log_relay_and_audit,
            req_id=req_id,
            key_id=key_id,
            key_label=key_label,
            requested_model=requested_model,
            channel=channel,
            upstream_url=base_url.rstrip("/") + "/messages",
            up_headers=up_headers,
            forward_payload=forward_payload,
            verdict=verdict,
            est_prompt_tok=est_prompt_tok,
            resp_headers=resp_headers,
            t0=t0,
            is_stream=is_stream,
            redact_egress=self.config.redact_dlp_egress,
            routed_lane_override=routed_lane_override,
        )

    async def handle_embeddings(
        self,
        request: Request,
        payload: Any,
    ) -> JSONResponse:
        """OpenAI-compatible POST /v1/embeddings pass-through with virtual key auth & model allowlist."""
        if not isinstance(payload, dict):
            return _openai_error(400, "Request body must be a JSON object.", err_type="invalid_request_error")
        raw_input = payload.get("input")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and raw_input and all(isinstance(x, str) for x in raw_input):
            if len(raw_input) > 128:
                return _openai_error(
                    400,
                    f"Embedding batch size {len(raw_input)} exceeds maximum allowed (128).",
                    err_type="invalid_request_error",
                    code="batch_too_large",
                )
            texts = raw_input
        else:
            return _openai_error(400, "`input` must be a non-empty string or list of strings.", err_type="invalid_request_error")

        requested_model = str(payload.get("model") or "text-embedding-3-small")
        key_rec, _profile, auth_err = await self._authenticate_chat_request(request, requested_model)
        if auth_err is not None:
            return auth_err

        est_tok = sum(max(1, len(t) // 4) for t in texts)
        if key_rec is not None:
            reserved = await asyncio.to_thread(self.key_store.reserve_tokens, key_rec.key_id, est_tok)
            if not reserved:
                return _openai_error(
                    429,
                    f"Daily token quota exceeded ({key_rec.daily_token_limit}).",
                    err_type="insufficient_quota",
                    code="daily_quota_exceeded",
                )

        self._inc_req_counter("primary", "enforce", "embeddings")
        channel = self._resolve_upstream_channel(IsolationLane.PRIMARY)
        use_real_http, base_url, api_key = self._resolve_upstream_credentials(channel)
        if not use_real_http:
            data_items = []
            for idx, txt in enumerate(texts):
                digest = hashlib.sha256(txt.encode("utf-8")).digest()
                raw_vec = [((b / 127.5) - 1.0) for b in digest[:16]]
                norm = math.sqrt(sum(v * v for v in raw_vec)) or 1.0
                data_items.append(
                    {"object": "embedding", "index": idx, "embedding": [round(v / norm, 6) for v in raw_vec]}
                )
            return JSONResponse(
                content={
                    "object": "list",
                    "data": data_items,
                    "model": requested_model,
                    "usage": {"prompt_tokens": est_tok, "total_tokens": est_tok},
                }
            )

        client = self._get_http_client()
        forward_emb = dict(payload)
        forward_emb["model"] = channel.model_map.get(requested_model, requested_model)
        try:
            up_resp = await client.post(
                base_url.rstrip("/") + "/embeddings",
                json=forward_emb,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                timeout=httpx.Timeout(channel.timeout_seconds, connect=10.0),
            )
            data = up_resp.json()
        except Exception as exc:
            if key_rec is not None:
                await asyncio.to_thread(self.key_store.consume_tokens, key_rec.key_id, -est_tok)
            logger.warning("Upstream embeddings error: %s", exc)
            return _openai_error(502, f"Upstream channel '{channel.name}' unavailable.", err_type="upstream_error")
        if up_resp.status_code >= 400:
            if key_rec is not None:
                await asyncio.to_thread(self.key_store.consume_tokens, key_rec.key_id, -est_tok)
        elif key_rec is not None and isinstance(data, dict):
            raw_usage = data.get("usage")
            usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
            tot = int(usage.get("total_tokens", est_tok))
            if tot != est_tok:
                await asyncio.to_thread(self.key_store.consume_tokens, key_rec.key_id, tot - est_tok)
        return JSONResponse(status_code=up_resp.status_code, content=data)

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
        protocol: str = "openai",
    ) -> None:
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
        is_shadow_evt = bool(routed_lane_override and routed_lane_override.startswith("shadow_"))
        audit_blocked = lane == IsolationLane.BLOCK and not is_shadow_evt
        audit_action = (
            "allow"
            if is_shadow_evt
            else (
                "block"
                if lane == IsolationLane.BLOCK
                else ("sanitize" if lane == IsolationLane.QUARANTINE else "allow")
            )
        )
        self.audit_store.record_event(
            AuditEvent(
                session_id=f"relay:{key_id}",
                role=key_label,
                direction="relay_ingress",
                tool_name=f"{protocol}:{model}",
                action=audit_action,
                blocked=audit_blocked,
                risk_score=verdict.risk_score,
                categories=verdict.categories,
                layer_triggered=verdict.layer_triggered,
                reason=f"[{routed_lane.upper()} -> {upstream}] {verdict.reason}",
                sanitized_preview=safe_preview,
                policy_refs=verdict.policy_refs,
                latency_ms=verdict.latency_ms,
            )
        )
