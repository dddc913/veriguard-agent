"""Application dependency container and Admin Control Plane authentication."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from veriguard.config import Settings
from veriguard.gateway.key_store import RelayKeyStore
from veriguard.gateway.relay_proxy import RelayGateway, _maybe_create_l3_llm
from veriguard.observability.audit_store import AuditEvent, PersistentAuditStore
from veriguard.proxy.hitl import HITLApprovalBroker
from veriguard.proxy.mcp_proxy import VeriGuardMCPFirewall
from veriguard.proxy.policy_schema import FirewallPolicy
from veriguard.security.content_policy import RelayIsolationConfig
from veriguard.security.engine import SecurityEngine

logger = logging.getLogger(__name__)

ADMIN_AUTH_MAX_FAILS = 10
ADMIN_AUTH_WINDOW_SECONDS = 300.0


class AppContext:
    """Per-app isolated runtime container for lazy stores, engines, and admin auth."""

    def __init__(self, settings: Settings) -> None:
        self.cfg = settings
        self._lock = threading.RLock()
        self._state: dict[str, Any] = {}
        self._engine_cache: dict[tuple[bool, bool, bool, tuple[str, ...]], SecurityEngine] = {}
        self._admin_fail_windows: dict[str, deque[float]] = {}

        token = settings.admin_token.strip()
        if not token:
            token = f"vg-admin-{secrets.token_hex(12)}"
            logger.warning(
                "VERIGUARD_ADMIN_TOKEN is not set. Generated ephemeral Admin Token for this session: %s",
                token,
            )
        self.effective_admin_token = token

    def has_agent_loaded(self) -> bool:
        return "agent" in self._state

    def require_admin(self, request: Request) -> None:
        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        with self._lock:
            win = self._admin_fail_windows.setdefault(client_ip, deque())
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
        if not token or not secrets.compare_digest(token, self.effective_admin_token):
            with self._lock:
                win = self._admin_fail_windows.setdefault(client_ip, deque())
                win.append(now)
                fail_count = len(win)
                if len(self._admin_fail_windows) > 512:
                    stale = [
                        k
                        for k, dq in self._admin_fail_windows.items()
                        if not dq or (now - dq[-1]) > ADMIN_AUTH_WINDOW_SECONDS
                    ]
                    for k in stale:
                        self._admin_fail_windows.pop(k, None)
            try:
                self.get_audit_store().record_event(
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
                        reason=f"Failed Admin token attempt ({fail_count}/{ADMIN_AUTH_MAX_FAILS}) from {client_ip}",
                    )
                )
            except Exception as exc:
                logger.warning("Failed to record admin auth failure audit event: %s", exc)
            raise HTTPException(
                status_code=401,
                detail="Admin authentication required (provide X-VeriGuard-Admin-Token or Bearer VERIGUARD_ADMIN_TOKEN).",
            )

    def get_audit_store(self) -> PersistentAuditStore:
        with self._lock:
            if "audit_store" not in self._state:
                self._state["audit_store"] = PersistentAuditStore(self.cfg.local_db_path)
            return self._state["audit_store"]

    def get_hitl(self) -> HITLApprovalBroker:
        with self._lock:
            if "hitl" not in self._state:
                self._state["hitl"] = HITLApprovalBroker(
                    self.get_audit_store(),
                    timeout_seconds=self.cfg.hitl_timeout_seconds,
                    webhooks=self.get_relay_gateway().webhooks,
                )
            return self._state["hitl"]

    def get_policy(self) -> FirewallPolicy:
        with self._lock:
            if "policy" not in self._state:
                p = Path(self.cfg.guard_policy_path)
                self._state["policy"] = FirewallPolicy.from_yaml(p) if p.exists() else FirewallPolicy()
            return self._state["policy"]

    def set_policy(self, new_policy: FirewallPolicy) -> None:
        with self._lock:
            self._state["policy"] = new_policy
            self._state.pop("firewall", None)

    def get_relay_config_boot(self) -> RelayIsolationConfig:
        with self._lock:
            if "relay_config_boot" not in self._state:
                p = Path(self.cfg.relay_policy_path)
                self._state["relay_config_boot"] = (
                    RelayIsolationConfig.from_yaml(p) if p.exists() else RelayIsolationConfig()
                )
            return self._state["relay_config_boot"]

    def get_security_engine(
        self,
        *,
        enable_onnx: bool | None = None,
        enable_embed: bool | None = None,
        enable_l3: bool | None = None,
    ) -> SecurityEngine:
        with self._lock:
            gw = self._state.get("relay_gateway")
            active_rc = gw.config if gw is not None else self.get_relay_config_boot()
            eff_onnx = (
                ((active_rc.routing.enable_onnx_l2 in (True, "auto")) or self.cfg.enable_onnx_guard)
                if enable_onnx is None
                else enable_onnx
            )
            eff_embed = (
                (active_rc.routing.enable_embed_l2 or self.cfg.enable_embedding_jailbreak_matcher)
                if enable_embed is None
                else enable_embed
            )
            eff_l3 = (
                (active_rc.routing.enable_l3_llm or self.cfg.enable_l2_guard)
                if enable_l3 is None
                else enable_l3
            )
            corpus_key = tuple(active_rc.routing.corpus_paths)
            cache_key = (eff_onnx, eff_embed, eff_l3, corpus_key)
            if cache_key not in self._engine_cache:
                base_tracker = self._state.get("shared_tracker")
                eng = SecurityEngine(
                    settings=self.cfg,
                    llm_client=_maybe_create_l3_llm(self.cfg, eff_l3),
                    enable_onnx=eff_onnx,
                    enable_embedding_matcher=eff_embed,
                    enable_l3_llm=eff_l3,
                    corpus_paths=list(corpus_key) or None,
                    session_tracker=base_tracker,
                    session_db_path=self.cfg.local_db_path,
                )
                self._state["shared_tracker"] = eng.session_tracker
                self._engine_cache[cache_key] = eng
            return self._engine_cache[cache_key]

    def get_firewall(self) -> VeriGuardMCPFirewall:
        with self._lock:
            if "firewall" not in self._state:
                pol = self.get_policy()
                base_tracker = self._state.get("shared_tracker")
                fw_sec = SecurityEngine(
                    settings=self.cfg,
                    llm_client=_maybe_create_l3_llm(self.cfg, pol.security.enable_l3_llm),
                    enable_onnx=(pol.security.enable_l2_onnx or self.cfg.enable_onnx_guard),
                    enable_embedding_matcher=(
                        pol.security.enable_l2_embedding or self.cfg.enable_embedding_jailbreak_matcher
                    ),
                    enable_l3_llm=(pol.security.enable_l3_llm or self.cfg.enable_l2_guard),
                    block_threshold=pol.security.block_threshold,
                    session_tracker=base_tracker,
                    session_db_path=self.cfg.local_db_path,
                )
                self._state["shared_tracker"] = fw_sec.session_tracker
                self._state["firewall"] = VeriGuardMCPFirewall(
                    policy=pol,
                    settings=self.cfg,
                    security_engine=fw_sec,
                    audit_store=self.get_audit_store(),
                    hitl_broker=self.get_hitl(),
                    webhooks=self.get_relay_gateway().webhooks,
                    role="developer",
                    server_id="demo-target-mcp",
                )
            return self._state["firewall"]

    def get_relay_key_store(self) -> RelayKeyStore:
        with self._lock:
            if "relay_keys" not in self._state:
                self._state["relay_keys"] = RelayKeyStore(self.cfg.local_db_path)
            return self._state["relay_keys"]

    def get_relay_gateway(self) -> RelayGateway:
        with self._lock:
            if "relay_gateway" not in self._state:
                boot_rc = self.get_relay_config_boot()
                eff_onnx = (boot_rc.routing.enable_onnx_l2 in (True, "auto")) or self.cfg.enable_onnx_guard
                eff_embed = boot_rc.routing.enable_embed_l2 or self.cfg.enable_embedding_jailbreak_matcher
                eff_l3 = boot_rc.routing.enable_l3_llm or self.cfg.enable_l2_guard
                base_tracker = self._state.get("shared_tracker")
                relay_sec = SecurityEngine(
                    settings=self.cfg,
                    llm_client=_maybe_create_l3_llm(self.cfg, eff_l3),
                    enable_onnx=eff_onnx,
                    enable_embedding_matcher=eff_embed,
                    enable_l3_llm=eff_l3,
                    corpus_paths=list(boot_rc.routing.corpus_paths) or None,
                    block_threshold=boot_rc.routing.block_threshold,
                    session_tracker=base_tracker,
                    session_db_path=self.cfg.local_db_path,
                )
                self._state["shared_tracker"] = relay_sec.session_tracker
                self._state["relay_gateway"] = RelayGateway(
                    settings=self.cfg,
                    config=boot_rc,
                    key_store=self.get_relay_key_store(),
                    audit_store=self.get_audit_store(),
                    security_engine=relay_sec,
                )
            return self._state["relay_gateway"]

    def get_agent(self) -> Any:
        with self._lock:
            if "agent" not in self._state:
                try:
                    from veriguard.agent.graph import VeriGuardAgent
                except ImportError as exc:
                    raise HTTPException(
                        status_code=501,
                        detail="Compliance Review Agent (LangGraph + Hybrid RAG) requires optional extras: pip install 'veriguard-agent[rag]'",
                    ) from exc
                self._state["agent"] = VeriGuardAgent(settings=self.cfg)
            return self._state["agent"]

    def get_tracer(self) -> Any:
        with self._lock:
            if "tracer" not in self._state:
                from veriguard.observability.tracer import ObservabilityTracer

                self._state["tracer"] = ObservabilityTracer(settings=self.cfg)
            return self._state["tracer"]

    def ensure_compliance_kb_initialized(self) -> Any:
        """Lazily initialize the compliance KB only when /api/v1/chat or /kb endpoints are called."""
        with self._lock:
            ag = self.get_agent()
            if ag.gateway.diff_mgr.get_active_version() is None:
                ag.gateway.diff_mgr.sync_directory(
                    self.cfg.corpus_v1_dir, version="v1.0", note="initial v1.0 compliance corpus"
                )
            return ag
