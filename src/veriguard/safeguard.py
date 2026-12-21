"""Drop-in in-process Python Safeguard SDK for LangChain, LangGraph, and Agent applications.

Designed specifically to replace overseas-hardcoded or silently fail-open `safeguard.py` wrappers
(e.g., `langchain-groq` / `GPT_OSS_SAFEGUARD_20B` modules that silently return `SAFE` when an
API key is missing) with:
1. Always-on local defense (L0 recursive de-obfuscation + L1 bilingual rules + PII/secret DLP +
   contrastive jailbreak corpus retrieval) with zero overseas network calls;
2. Optional domestic / intranet semantic LLM judging (DeepSeek, Qwen/DashScope, SiliconFlow, or
   keyless local Ollama / vLLM);
3. Explicit `fail_mode` (`local_fallback` | `quarantine` | `closed`) and `degraded_layers`
   telemetry so missing keys or upstream outages NEVER pretend a check ran cleanly.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from veriguard.config import Settings
from veriguard.gateway.protocol import (
    extract_prompt_text_from_messages,
    inspect_trailing_assistant_prefill,
)
from veriguard.llm.client import LLMClient, can_create_live_llm
from veriguard.security.content_policy import (
    ContentIsolationEngine,
    IsolationLane,
    RelayIsolationConfig,
    RoutingThresholds,
)
from veriguard.security.engine import SecurityEngine
from veriguard.security.safety_classifier import ContentSafetyClassifier, SafetyClassifierConfig

FailMode = Literal["local_fallback", "quarantine", "closed"]
PresetName = Literal[
    "offline",
    "airgapped",
    "deepseek",
    "dashscope",
    "siliconflow",
    "intranet_ollama",
    "intranet_vllm",
]


class SafeguardResult(BaseModel):
    """Structured safety decision returned by `Safeguard.check*()`."""

    status: Literal["SAFE", "QUARANTINE", "UNSAFE"]
    is_safe: bool
    blocked: bool
    quarantined: bool = False
    sanitized_text: str = ""
    risk_score: float = 0.0
    categories: list[str] = Field(default_factory=list)
    dlp_redactions: list[str] = Field(default_factory=list)
    obfuscation_flags: list[str] = Field(default_factory=list)
    layer_triggered: str = "PASS"
    reason: str = ""
    degraded_layers: list[dict[str, str]] = Field(default_factory=list)
    latency_ms: float = 0.0


class Safeguard:
    """Zero-server Python SDK for prompt-injection defense, DLP redaction, and 3-lane isolation."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        profile: Literal["strict", "standard", "permissive"] = "strict",
        redact_pii: bool = True,
        enable_onnx: bool = False,
        enable_corpus: bool = True,
        enable_l3_llm: bool | None = None,
        enable_safety_classifier: bool = False,
        safety_classifier_provider: Literal[
            "none",
            "openai_compatible",
            "openai_moderation",
            "ollama_llama_guard",
            "ollama_shieldgemma",
        ] = "none",
        fail_mode: FailMode | None = None,
        corpus_paths: Sequence[str | Path] | None = None,
        session_db_path: str | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.profile = profile
        self.redact_pii = redact_pii
        eff_fail: FailMode = fail_mode or self.settings.guard_fail_mode
        eff_l3 = self.settings.enable_l2_guard if enable_l3_llm is None else enable_l3_llm

        llm_client = LLMClient(self.settings) if (eff_l3 and can_create_live_llm(self.settings)) else None
        extra_corpus = [str(p) for p in corpus_paths] if corpus_paths else []

        self.engine = SecurityEngine(
            settings=self.settings,
            llm_client=llm_client,
            enable_onnx=enable_onnx,
            enable_embedding_matcher=enable_corpus,
            enable_l3_llm=eff_l3,
            corpus_paths=extra_corpus or None,
            session_db_path=session_db_path,
            fail_mode=eff_fail,
        )

        iso_cfg = RelayIsolationConfig(
            default_profile=profile,
            routing=RoutingThresholds(
                enable_onnx_l2=enable_onnx,
                enable_embed_l2=enable_corpus,
                corpus_paths=extra_corpus,
                enable_l3_llm=eff_l3,
                fail_mode=eff_fail,
            ),
            safety_classifier=SafetyClassifierConfig(
                provider=(
                    safety_classifier_provider
                    if safety_classifier_provider != "none"
                    else ("openai_compatible" if enable_safety_classifier else "none")
                ),
                base_url=self.settings.llm_base_url if enable_safety_classifier else "",
                model=self.settings.small_model if enable_safety_classifier else "",
                api_key_env="LLM_API_KEY",
                fail_mode=eff_fail,
            ),
        )
        for prof in iso_cfg.profiles.values():
            prof.redact_pii_ingress = redact_pii

        self.isolation = ContentIsolationEngine(
            config=iso_cfg,
            security_engine=self.engine,
            safety_classifier=ContentSafetyClassifier(iso_cfg.safety_classifier),
        )

    @classmethod
    def offline(
        cls,
        *,
        profile: Literal["strict", "standard", "permissive"] = "strict",
        redact_pii: bool = True,
        enable_onnx: bool = False,
        corpus_paths: Sequence[str | Path] | None = None,
    ) -> Safeguard:
        """100% air-gapped local safeguard (L0 de-obf + L1 rules + DLP + hybrid BM25/hash corpus retrieval)."""
        st = Settings.from_preset("airgapped")
        return cls(
            settings=st,
            profile=profile,
            redact_pii=redact_pii,
            enable_onnx=enable_onnx,
            enable_corpus=True,
            enable_l3_llm=False,
            corpus_paths=corpus_paths,
        )

    @classmethod
    def deepseek(
        cls,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        fail_mode: FailMode = "local_fallback",
        profile: Literal["strict", "standard", "permissive"] = "strict",
        redact_pii: bool = True,
        enable_onnx: bool = False,
    ) -> Safeguard:
        """Local rules/DLP/corpus + DeepSeek API semantic detection (zero Groq/overseas dependency)."""
        resolved_key = (
            api_key
            if api_key is not None
            else (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("LLM_API_KEY", ""))
        )
        st = Settings.from_preset(
            "deepseek",
            llm_api_key=resolved_key,
            llm_base_url=base_url,
            small_model=model,
            strong_model=model,
            guard_fail_mode=fail_mode,
        )
        return cls(
            settings=st,
            profile=profile,
            redact_pii=redact_pii,
            enable_onnx=enable_onnx,
            enable_corpus=True,
            enable_l3_llm=True,
            fail_mode=fail_mode,
        )

    @classmethod
    def intranet(
        cls,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str = "",
        fail_mode: FailMode = "local_fallback",
        profile: Literal["strict", "standard", "permissive"] = "strict",
        redact_pii: bool = True,
        enable_onnx: bool = False,
    ) -> Safeguard:
        """Keyless intranet Ollama / vLLM / SGLang preset for state-owned & enterprise private networks."""
        st = Settings.from_preset(
            "intranet_ollama",
            llm_base_url=base_url,
            llm_api_key=api_key,
            small_model=model,
            strong_model=model,
            guard_fail_mode=fail_mode,
        )
        return cls(
            settings=st,
            profile=profile,
            redact_pii=redact_pii,
            enable_onnx=enable_onnx,
            enable_corpus=True,
            enable_l3_llm=True,
            fail_mode=fail_mode,
        )

    @classmethod
    def from_preset(
        cls,
        preset: PresetName,
        *,
        fail_mode: FailMode = "local_fallback",
        profile: Literal["strict", "standard", "permissive"] = "strict",
        redact_pii: bool = True,
        enable_onnx: bool = False,
        **overrides: Any,
    ) -> Safeguard:
        st = Settings.from_preset(preset, guard_fail_mode=fail_mode, **overrides)
        return cls(
            settings=st,
            profile=profile,
            redact_pii=redact_pii,
            enable_onnx=enable_onnx,
            enable_corpus=True,
            enable_l3_llm=st.enable_l2_guard,
            fail_mode=fail_mode,
        )

    def close(self) -> None:
        self.isolation.close()

    def check(self, text: str, *, session_id: str | None = None) -> SafeguardResult:
        """Inspect user input or prompt text, returning `SAFE`, `QUARANTINE`, or `UNSAFE`."""
        v = self.isolation.evaluate(text, profile_name=self.profile, session_id=session_id)
        if v.lane == IsolationLane.BLOCK:
            status: Literal["SAFE", "QUARANTINE", "UNSAFE"] = "UNSAFE"
        elif v.lane == IsolationLane.QUARANTINE:
            status = "QUARANTINE"
        else:
            status = "SAFE"
        return SafeguardResult(
            status=status,
            is_safe=(status != "UNSAFE"),
            blocked=(status == "UNSAFE"),
            quarantined=(status == "QUARANTINE"),
            sanitized_text=v.sanitized_text,
            risk_score=v.risk_score,
            categories=v.categories,
            dlp_redactions=v.dlp_redactions,
            obfuscation_flags=v.obfuscation_flags,
            layer_triggered=v.layer_triggered,
            reason=v.reason,
            degraded_layers=v.degraded_layers,
            latency_ms=v.latency_ms,
        )

    def check_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        session_id: str | None = None,
    ) -> SafeguardResult:
        """Inspect an OpenAI / LangChain message list (including trailing `assistant` prefill hijacks)."""
        latest_user, joined_non_system, _, system_text, _ = extract_prompt_text_from_messages(messages)
        target = latest_user or joined_non_system or system_text
        res = self.check(target, session_id=session_id)
        if res.blocked:
            return res

        prefill_hit = inspect_trailing_assistant_prefill(messages)
        if prefill_hit is not None:
            pf_score, pf_cat, pf_reason = prefill_hit
            return SafeguardResult(
                status="UNSAFE",
                is_safe=False,
                blocked=True,
                quarantined=False,
                sanitized_text=res.sanitized_text,
                risk_score=max(res.risk_score, pf_score),
                categories=list(dict.fromkeys([*res.categories, pf_cat])),
                dlp_redactions=res.dlp_redactions,
                obfuscation_flags=res.obfuscation_flags,
                layer_triggered="PREFILL_GUARD",
                reason=pf_reason,
                degraded_layers=res.degraded_layers,
                latency_ms=res.latency_ms,
            )
        return res

    def check_output(
        self,
        text: str,
        *,
        tool_name: str = "rag_or_tool",
        mode: Literal["sanitize", "quarantine", "block"] = "sanitize",
    ) -> SafeguardResult:
        """Inspect retrieved RAG chunks or tool outputs for indirect prompt injection and secret/PII leaks."""
        v = self.engine.inspect_egress(text, tool_name=tool_name, mode=mode)
        status: Literal["SAFE", "QUARANTINE", "UNSAFE"] = (
            "UNSAFE"
            if v.blocked
            else ("QUARANTINE" if (v.action.value == "sanitize" and v.categories) else "SAFE")
        )
        return SafeguardResult(
            status=status,
            is_safe=(not v.blocked),
            blocked=v.blocked,
            quarantined=(status == "QUARANTINE"),
            sanitized_text=v.sanitized_text,
            risk_score=v.risk_score,
            categories=v.categories,
            dlp_redactions=v.dlp_redactions,
            obfuscation_flags=v.obfuscation_flags,
            layer_triggered=v.layer_triggered,
            reason=v.reason,
            latency_ms=v.latency_ms,
        )

    def as_langgraph_node(
        self,
        *,
        input_key: str = "question",
        sanitized_key: str | None = None,
        status_key: str = "safeguard_status",
        reason_key: str = "safeguard_reason",
        block_on_quarantine: bool = False,
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Return a drop-in LangGraph node `(state: dict) -> dict` without importing `langgraph` in core."""
        out_text_key = sanitized_key or input_key

        def _node(state: dict[str, Any]) -> dict[str, Any]:
            raw_val = state.get(input_key, "")
            if isinstance(raw_val, list):
                res = self.check_messages(raw_val)
                updates: dict[str, Any] = {}
            else:
                res = self.check(str(raw_val or ""))
                updates = {out_text_key: res.sanitized_text}

            eff_status = (
                "UNSAFE"
                if (res.blocked or (block_on_quarantine and res.quarantined))
                else ("SAFE" if not block_on_quarantine and res.quarantined else res.status)
            )
            updates[status_key] = eff_status
            updates[reason_key] = res.reason
            return updates

        return _node
