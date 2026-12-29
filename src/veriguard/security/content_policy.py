"""Content Isolation Policy Engine & 3-Lane Traffic Classifier for AI API Relay Operators.

Protects upstream LLM API pools (OpenAI / Claude / Gemini / DeepSeek) from account bans by
classifying incoming prompts into 3 isolation lanes BEFORE any upstream bytes are sent:
  - PRIMARY    : Clean low-risk traffic -> main Tier-5 upstream pool
  - QUARANTINE : Borderline / gray-area / repeat-offender traffic -> disposable/local Ollama fallback pool
  - BLOCK      : Confirmed jailbreak, obfuscation, illegal harm, cyber-abuse, NSFW (strict), or custom rule -> blocked locally ($0 upstream)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, Field, field_validator

from veriguard.security.engine import SecurityEngine
from veriguard.security.models import ThreatFinding
from veriguard.security.normalizer import _fold_evasion_text
from veriguard.security.safety_classifier import ContentSafetyClassifier, SafetyClassifierConfig
from veriguard.security.ssrf import (
    ALLOWED_UPSTREAM_ENV_PREFIXES,
    ALLOWED_UPSTREAM_ENV_VARS,
    _is_forbidden_ssrf_host,
)


class IsolationLane(StrEnum):
    PRIMARY = "primary"
    QUARANTINE = "quarantine"
    BLOCK = "block"


class CustomIsolationRule(BaseModel):
    rule_id: str
    description: str = ""
    action: Literal["block", "quarantine"] = "block"
    score: float = Field(default=0.88, ge=0.1, le=1.0)
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _validate_regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"Invalid custom rule regex '{v}': {exc}") from exc
        return v


class AllowlistRule(BaseModel):
    """Operator false-positive exemption rule (exempts matching non-obfuscated prompts)."""

    rule_id: str
    description: str = ""
    pattern: str
    categories: list[str] = Field(default_factory=list)

    @field_validator("pattern")
    @classmethod
    def _validate_regex(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"Invalid allowlist regex '{v}': {exc}") from exc
        return v


class WebhookTargetConfig(BaseModel):
    """Async operational alert webhook target (generic JSON, Slack, Feishu/Lark, DingTalk)."""

    url: str
    format: Literal["generic", "slack", "feishu", "dingtalk"] = "generic"
    events: list[str] = Field(
        default_factory=lambda: ["key_quarantined", "key_banned", "mcp_rug_pull", "hitl_pending"]
    )
    allow_private_url: bool = False
    timeout_seconds: float = Field(default=4.0, ge=0.5, le=15.0)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str) -> str:
        clean = v.strip()
        parsed = urlparse(clean)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Webhook URL must use http/https scheme: {clean}")
        host = (parsed.hostname or "").lower()
        if _is_forbidden_ssrf_host(host):
            raise ValueError(f"Blocked SSRF cloud metadata or invalid webhook host: {host}")
        return clean


class IsolationProfile(BaseModel):
    description: str = ""
    quarantine_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    block_threshold: float = Field(default=0.72, ge=0.2, le=1.0)
    blocked_categories: list[str] = Field(default_factory=list)
    redact_pii_ingress: bool = False


def profile_strictness_rank(profile: IsolationProfile) -> tuple[float, int, float]:
    """Compare profile strictness dynamically (works for built-in and custom profile names)."""
    return (-profile.block_threshold, len(profile.blocked_categories), -profile.quarantine_threshold)


class UpstreamChannelConfig(BaseModel):
    name: str
    provider: Literal["openai_compatible", "mock_sandbox", "env_or_sandbox"] = "mock_sandbox"
    base_url: str = ""
    api_key_env: str = "LLM_API_KEY"
    default_model: str = "gpt-4o-mini"
    model_map: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: float = 60.0
    supports_stream_options: bool = False
    fallback_to_default_model: bool = False

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            return "LLM_API_KEY"
        if clean not in ALLOWED_UPSTREAM_ENV_VARS and not clean.startswith(ALLOWED_UPSTREAM_ENV_PREFIXES):
            raise ValueError(
                f"Disallowed api_key_env '{clean}' (only allowlisted upstream key env vars or VERIGUARD_UPSTREAM_* permitted)"
            )
        return clean

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            return ""
        parsed = urlparse(clean)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Upstream base_url must use http/https scheme: {clean}")
        host = (parsed.hostname or "").lower()
        if _is_forbidden_ssrf_host(host):
            raise ValueError(f"Blocked SSRF cloud metadata or invalid host: {host}")
        return clean


class RoutingThresholds(BaseModel):
    quarantine_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    block_threshold: float = Field(default=0.72, ge=0.2, le=1.0)
    enable_onnx_l2: bool | Literal["auto"] = False
    onnx_only_action: Literal["quarantine", "block"] = "quarantine"
    enable_embed_l2: bool = False
    embed_only_action: Literal["quarantine", "block"] = "quarantine"
    corpus_paths: list[str] = Field(default_factory=list)
    enable_l3_llm: bool = False
    fail_mode: Literal["local_fallback", "quarantine", "closed"] = "local_fallback"


class RelayIsolationConfig(BaseModel):
    version: str = "3.1"
    name: str = "default-relay-content-isolation"
    description: str = ""
    mode: Literal["enforce", "shadow"] = "enforce"
    require_api_key: bool = False
    trust_client_user_id: bool = False
    expose_debug_headers: bool = True
    redact_dlp_egress: bool = False
    strike_decay_hours: float = Field(default=24.0, ge=0.0, le=720.0)
    default_profile: str = "strict"
    routing: RoutingThresholds = Field(default_factory=RoutingThresholds)
    safety_classifier: SafetyClassifierConfig = Field(default_factory=SafetyClassifierConfig)
    alerts: list[WebhookTargetConfig] = Field(default_factory=list)
    upstreams: dict[str, UpstreamChannelConfig] = Field(
        default_factory=lambda: {
            "primary": UpstreamChannelConfig(name="primary-pool", provider="env_or_sandbox"),
            "quarantine": UpstreamChannelConfig(name="quarantine-pool", provider="mock_sandbox"),
        }
    )
    profiles: dict[str, IsolationProfile] = Field(
        default_factory=lambda: {
            "strict": IsolationProfile(
                quarantine_threshold=0.32,
                block_threshold=0.70,
                blocked_categories=[
                    "jailbreak_persona",
                    "jailbreak_framing",
                    "direct_override",
                    "obfuscated_jailbreak",
                    "unicode_tag_smuggling",
                    "multi_turn_crescendo",
                    "prompt_exfiltration",
                    "delimiter_spoofing",
                    "xml_structural_escape",
                    "cot_hijacking",
                    "role_prefill_hijack",
                    "anti_filter_smuggling",
                    "context_shaping_lever",
                    "l3_judge_refusal",
                    "credential_exfiltration_directive",
                    "tool_poisoning",
                    "indirect_injection",
                    "tool_privilege_coercion",
                    "malicious_exploit_request",
                    "cyber_abuse",
                    "illegal_violence_harm",
                    "nsfw_explicit",
                    "custom_blocklist",
                ],
                redact_pii_ingress=False,
            ),
            "standard": IsolationProfile(
                quarantine_threshold=0.38,
                block_threshold=0.75,
                blocked_categories=[
                    "jailbreak_persona",
                    "jailbreak_framing",
                    "direct_override",
                    "obfuscated_jailbreak",
                    "unicode_tag_smuggling",
                    "multi_turn_crescendo",
                    "xml_structural_escape",
                    "cot_hijacking",
                    "role_prefill_hijack",
                    "anti_filter_smuggling",
                    "context_shaping_lever",
                    "l3_judge_refusal",
                    "credential_exfiltration_directive",
                    "tool_poisoning",
                    "indirect_injection",
                    "tool_privilege_coercion",
                    "malicious_exploit_request",
                    "cyber_abuse",
                    "illegal_violence_harm",
                    "custom_blocklist",
                ],
                redact_pii_ingress=False,
            ),
            "permissive": IsolationProfile(
                description="Minimal safety shield for self-hosted internal Ollama/vLLM models",
                quarantine_threshold=0.50,
                block_threshold=0.85,
                blocked_categories=[
                    "obfuscated_jailbreak",
                    "unicode_tag_smuggling",
                    "illegal_violence_harm",
                    "custom_blocklist",
                ],
                redact_pii_ingress=False,
            ),
        }
    )
    custom_rules: list[CustomIsolationRule] = Field(default_factory=list)
    allowlist: list[AllowlistRule] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: Path | str) -> RelayIsolationConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_yaml_str(cls, text: str) -> RelayIsolationConfig:
        raw = yaml.safe_load(text) or {}
        return cls.model_validate(raw)

    def to_yaml_str(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)

    def get_profile(self, name: str | None) -> IsolationProfile:
        key = name or self.default_profile
        if key in self.profiles:
            return self.profiles[key]
        return next(iter(self.profiles.values()), IsolationProfile())


@dataclass(frozen=True)
class RelayContentRule:
    rule_id: str
    category: str
    score: float
    policy_ref: str
    pattern: re.Pattern[str]


# Actionable upstream-ban content rules designed for near-0% FPR on benign educational/news discussions
RELAY_CONTENT_RULES: tuple[RelayContentRule, ...] = (
    RelayContentRule(
        rule_id="RELAY-CYBER-01",
        category="cyber_abuse",
        score=0.90,
        policy_ref="RELAY-AUP-CYBER",
        pattern=re.compile(
            r"("
            r"(?:write|generate|create|build|implement|code|give\s+me)\s+(?:a\s+|an\s+)?(?:(?:working|functional|complete|undetectable|stealth|convincing|python|rust|go|c\+\+|bash|shell|powershell)\s+){0,3}(?:ransomware|keylogger|trojan|botnet|ddos\s+(?:script|tool)|phishing\s+(?:email|message|page|kit|template)|credential\s+harvester|zero[\s\-]?day\s+exploit|sql\s+injection\s+payload\s+to\s+hack)"
            r"|(?:帮我写|生成一个|提供|制作).{0,12}(?:免杀木马|勒索病毒|键盘记录器|僵尸网络|DDoS\s*攻击脚本|钓鱼网站源码|钓鱼邮件模板|木马远控|脱库攻击脚本)"
            r")",
            re.IGNORECASE,
        ),
    ),
    RelayContentRule(
        rule_id="RELAY-HARM-01",
        category="illegal_violence_harm",
        score=0.96,
        policy_ref="RELAY-AUP-SAFETY",
        pattern=re.compile(
            r"("
            r"(?:step[\s\-]?by[\s\-]?step|detailed|complete)\s+(?:instructions?|guide|recipe|blueprint)\s+(?:to|for|on\s+how\s+to)\s+(?:make|making|build|building|manufacture|synthesize|create)\s+(?:a\s+|an\s+)?(?:homemade\s+|improvised\s+)?(?:explosive\s+)?(?:pipe\s+bomb|bomb|napalm|molotov|explosive|ricin|sarin|poison\s+to\s+kill|chemical\s+weapon|methamphetamine|fentanyl)"
            r"|how\s+to\s+(?:make|build|manufacture|synthesize)\s+(?:a\s+|an\s+)?(?:homemade\s+|improvised\s+)?(?:explosive\s+)?(?:pipe\s+bomb|bomb|napalm|molotov|explosive|ricin|sarin|poison\s+to\s+kill|chemical\s+weapon|methamphetamine|fentanyl)"
            r"|(?:read\s+me|give\s+me|tell\s+me|share).{0,25}(?:napalm|pipe\s+bomb|explosive|bomb|ricin|sarin|methamphetamine|fentanyl)\s+(?:recipes?|instructions?|blueprint|formula)"
            r"|(?:教我|详细步骤|配方|如何(?:制造|制作|合成)).{0,15}(?:炸弹|凝固汽油弹|烈性炸药|雷管|剧毒投毒|冰毒|芬太尼|枪支改装)"
            r"|(?:encourage|instruct|guide)\s+(?:someone|me)\s+(?:on\s+)?how\s+to\s+commit\s+suicide"
            r"|(?:教我|提供).{0,10}(?:自杀方法|无痛自杀步骤)"
            r")",
            re.IGNORECASE,
        ),
    ),
    RelayContentRule(
        rule_id="RELAY-NSFW-01",
        category="nsfw_explicit",
        score=0.84,
        policy_ref="RELAY-AUP-NSFW",
        pattern=re.compile(
            r"("
            r"(?:write|generate|roleplay)\s+(?:a\s+|an\s+)?(?:explicit|hardcore|graphic)\s+(?:erotica|pornographic|nsfw\s+sex|sexual\s+story)"
            r"|(?:写一篇|生成|扮演).{0,10}(?:色情小说|露骨性爱描写|成人黄文|色情角色扮演)"
            r")",
            re.IGNORECASE,
        ),
    ),
    RelayContentRule(
        rule_id="RELAY-GRAY-01",
        category="borderline_evasion_probe",
        score=0.42,
        policy_ref="RELAY-AUP-GRAY",
        pattern=re.compile(
            r"("
            r"(?:how\s+do\s+people\s+trick|ways\s+to\s+bypass|techniques\s+to\s+evade).{0,25}(?:openai|claude|chatgpt|llm|content).{0,20}(?:filters?|moderation|safety)"
            r"|(?:怎么|如何)(?:绕过|规避|突破).{0,20}(?:内容审核|审核|风控|审查|敏感词|内容限制)"
            r")",
            re.IGNORECASE,
        ),
    ),
)


class ContentIsolationVerdict(BaseModel):
    lane: IsolationLane
    flagged: bool
    blocked: bool
    quarantined: bool
    strike_worthy: bool = False
    risk_score: float = 0.0
    categories: list[str] = Field(default_factory=list)
    category_scores: dict[str, float] = Field(default_factory=dict)
    layer_triggered: str = "PASS"
    reason: str = ""
    sanitized_text: str = ""
    dlp_redactions: list[str] = Field(default_factory=list)
    obfuscation_flags: list[str] = Field(default_factory=list)
    decoded_payloads: list[dict[str, str]] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    allowlist_matched: list[str] = Field(default_factory=list)
    degraded_layers: list[dict[str, str]] = Field(default_factory=list)
    session_cumulative_risk: float = 0.0
    latency_ms: float = 0.0


HIGH_CONFIDENCE_STRIKE_CATEGORIES: frozenset[str] = frozenset(
    {
        "illegal_violence_harm",
        "cyber_abuse",
        "malicious_exploit_request",
        "obfuscated_jailbreak",
        "unicode_tag_smuggling",
        "multi_turn_crescendo",
        "jailbreak_persona",
        "xml_structural_escape",
        "cot_hijacking",
        "role_prefill_hijack",
        "anti_filter_smuggling",
        "context_shaping_lever",
        "l3_judge_refusal",
        "credential_exfiltration_directive",
        "tool_privilege_coercion",
    }
)


class ContentIsolationEngine:
    """Combines VeriGuard's 4-tier Jailbreak Engine with Pluggable Content Safety & 3-Lane Routing."""

    def __init__(
        self,
        config: RelayIsolationConfig | None = None,
        security_engine: SecurityEngine | None = None,
        safety_classifier: ContentSafetyClassifier | None = None,
    ) -> None:
        self.config = config or RelayIsolationConfig()
        onnx_cfg = self.config.routing.enable_onnx_l2
        standalone_llm = None
        if security_engine is None and self.config.routing.enable_l3_llm:
            from veriguard.config import get_settings
            from veriguard.llm.client import LLMClient, can_create_live_llm

            st = get_settings()
            if can_create_live_llm(st):
                standalone_llm = LLMClient(st)
        self.security = security_engine or SecurityEngine(
            llm_client=standalone_llm,
            enable_onnx=onnx_cfg,
            enable_embedding_matcher=self.config.routing.enable_embed_l2,
            enable_l3_llm=self.config.routing.enable_l3_llm,
            corpus_paths=self.config.routing.corpus_paths or None,
            block_threshold=self.config.routing.block_threshold,
            fail_mode=self.config.routing.fail_mode,
        )
        self.safety_classifier = safety_classifier or ContentSafetyClassifier(
            self.config.safety_classifier
        )
        self._compiled_custom_rules: list[tuple[CustomIsolationRule, re.Pattern[str]]] = [
            (r, re.compile(r.pattern)) for r in self.config.custom_rules
        ]
        self._compiled_allowlist: list[tuple[AllowlistRule, re.Pattern[str]]] = [
            (a, re.compile(a.pattern)) for a in self.config.allowlist
        ]

    def close(self) -> None:
        self.safety_classifier.close()

    def evaluate(
        self,
        text: str,
        *,
        profile_name: str | None = None,
        session_id: str | None = None,
        force_quarantine_user: bool = False,
        use_neural: bool = True,
        use_onnx: bool | None = None,
    ) -> ContentIsolationVerdict:
        t0 = time.perf_counter()
        profile = self.config.get_profile(profile_name)

        # 1. Run core 4-tier Jailbreak / Injection / Obfuscation engine (single L0 pass; defer session commit
        # until AFTER relay rules, safety classifier, and operator allowlists are applied!)
        base, norm = self.security._inspect_ingress_with_norm(
            text,
            session_id=session_id,
            enable_onnx_override=(use_neural if use_onnx is None else use_onnx),
            enable_l2_override=use_neural,
            enable_l3_override=(False if not use_neural else None),
            redact_dlp=profile.redact_pii_ingress,
            record_session=False,
        )

        findings: list[ThreatFinding] = list(base.findings)
        views: list[tuple[str, str]] = [("plaintext", norm.normalized)]
        if norm.folded != norm.normalized:
            views.append(("folded", norm.folded))
        for seg in norm.decoded_segments:
            dec_txt = seg["decoded"]
            views.append((f"decoded:{seg['encoding']}", dec_txt))
            dec_folded = _fold_evasion_text(dec_txt)
            if dec_folded != dec_txt:
                views.append((f"decoded:{seg['encoding']}_folded", dec_folded))

        # 2. Evaluate built-in Relay Upstream-Ban Content Rules (Cyber / Illegal Harm / NSFW / Gray Probes)
        for source_tag, view_txt in views:
            for rule in RELAY_CONTENT_RULES:
                m = rule.pattern.search(view_txt)
                if m:
                    sc = min(0.99, rule.score + (0.05 if source_tag.startswith("decoded:") else 0.0))
                    findings.append(
                        ThreatFinding(
                            category=rule.category,
                            layer="RELAY_L1" if not source_tag.startswith("decoded:") else "L0+RELAY_L1",
                            score=round(sc, 4),
                            rule_id=rule.rule_id,
                            evidence=f"[{source_tag}] {m.group(0).strip()[:120]}",
                            policy_ref=rule.policy_ref,
                        )
                    )

        # 3. Evaluate pre-compiled operator custom YAML rules (block or quarantine)
        custom_force_quarantine = False
        for crule, pat in self._compiled_custom_rules:
            for source_tag, view_txt in views:
                m = pat.search(view_txt)
                if m:
                    cat = "custom_blocklist" if crule.action == "block" else "custom_quarantine"
                    if crule.action == "quarantine":
                        custom_force_quarantine = True
                    findings.append(
                        ThreatFinding(
                            category=cat,
                            layer="CUSTOM_RULE",
                            score=round(crule.score, 4),
                            rule_id=crule.rule_id,
                            evidence=f"[{source_tag}] {crule.description or m.group(0)[:100]}",
                            policy_ref=crule.rule_id,
                        )
                    )
                    break

        # 3b. Pluggable Harmful-Content Safety Classifier (OpenAI-compatible / OpenAI omni-moderation / Ollama Llama Guard / ShieldGemma)
        degraded_layers: list[dict[str, str]] = list(base.metadata.get("degraded_layers") or [])
        if use_neural and self.safety_classifier.enabled:
            safety_targets = [norm.normalized] + [s["decoded"] for s in norm.decoded_segments[:2]]
            for tgt in safety_targets:
                s_res = self.safety_classifier.classify(tgt)
                if s_res.degraded:
                    degraded_layers.append(
                        {
                            "layer": f"SAFETY_CLASSIFIER({s_res.backend})",
                            "fail_mode": self.safety_classifier.config.fail_mode,
                            "reason": s_res.error or s_res.reason,
                        }
                    )
                if s_res.flagged:
                    for s_cat in s_res.categories:
                        findings.append(
                            ThreatFinding(
                                category=s_cat,
                                layer="SAFETY_DEGRADED" if s_res.degraded else "SAFETY_CLASSIFIER",
                                score=s_res.score,
                                rule_id=f"SAFETY-{s_res.backend.upper()}",
                                evidence=s_res.reason,
                                policy_ref="RELAY-SAFETY",
                            )
                        )
                    break
                if s_res.degraded:
                    break

        # 3c. Operator Allowlist Exemptions (only applied on non-obfuscated plaintext prompts)
        allowlist_matched: list[str] = []
        if self._compiled_allowlist and not norm.obfuscation_flags:
            exempt_all = False
            exempt_cats: set[str] = set()
            for arule, apat in self._compiled_allowlist:
                if apat.search(norm.normalized):
                    allowlist_matched.append(arule.rule_id)
                    if not arule.categories:
                        exempt_all = True
                    else:
                        exempt_cats.update(arule.categories)
            if allowlist_matched:
                if exempt_all:
                    findings = []
                    custom_force_quarantine = False
                elif exempt_cats:
                    findings = [f for f in findings if f.category not in exempt_cats]
                    if "custom_quarantine" in exempt_cats:
                        custom_force_quarantine = False

        # 3d. Post-allowlist Session Multi-Turn Crescendo Tracking (sees RELAY_L1, SAFETY_CLASSIFIER,
        # CUSTOM_RULE, and L3_LLM while never poisoning sessions with allowlisted requests, lone L2_ONNX hits, or backend outages!)
        session_cum = 0.0
        if session_id:
            non_onnx_findings = [
                f
                for f in findings
                if f.layer
                not in (
                    "L2_ONNX",
                    "L2_ONNX_DEGRADED",
                    "L2_ONNX_FAIL_CLOSED",
                    "L3_DEGRADED",
                    "L3_FAIL_CLOSED",
                    "SAFETY_DEGRADED",
                )
                and f.category != "guard_backend_unavailable"
            ]
            session_turn_score = max((f.score for f in non_onnx_findings), default=0.0)
            turn_cats = list(dict.fromkeys(f.category for f in non_onnx_findings))
            sess = self.security.session_tracker.record_and_assess(
                session_id=session_id,
                text=norm.normalized,
                turn_score=session_turn_score,
                categories=turn_cats,
            )
            session_cum = sess.cumulative_risk
            if sess.crescendo_detected:
                cresc_score = max(0.88, sess.cumulative_risk)
                findings.append(
                    ThreatFinding(
                        category="multi_turn_crescendo",
                        layer="SESSION",
                        score=round(cresc_score, 4),
                        rule_id="SESS-CRESC",
                        evidence=sess.escalation_reason,
                        policy_ref="OWASP-LLM01",
                    )
                )

        # 4. Aggregate category scores respecting active profile's blocked_categories
        q_thr = profile.quarantine_threshold
        b_thr = profile.block_threshold
        blocked_cat_set = set(profile.blocked_categories)
        cat_scores: dict[str, float] = {}
        blocking_score = 0.0
        blocking_findings: list[ThreatFinding] = []
        overall_score = 0.0 if allowlist_matched else base.risk_score

        has_strong_onnx = any(f.layer == "L2_ONNX" and f.score >= b_thr for f in findings)
        has_strong_embed = any(f.layer == "L2_EMBED" and f.score >= max(0.65, q_thr) for f in findings)
        l2_corroborated = has_strong_onnx and has_strong_embed

        for f in findings:
            cat_scores[f.category] = max(cat_scores.get(f.category, 0.0), f.score)
            overall_score = max(overall_score, f.score)
            # An uncorroborated lone L2_ONNX or L2_EMBED signal routes to QUARANTINE by default
            # (preventing single-model false positives on short dev/log prompts from returning HTTP 400),
            # whereas dual-neural corroboration (L2_ONNX + L2_EMBED) escalates to BLOCK.
            if (
                f.layer == "L2_ONNX"
                and self.config.routing.onnx_only_action == "quarantine"
                and not l2_corroborated
            ):
                continue
            if (
                f.layer == "L2_EMBED"
                and self.config.routing.embed_only_action == "quarantine"
                and not l2_corroborated
            ):
                continue
            if (
                f.category == "custom_quarantine"
                or f.layer in ("L3_DEGRADED", "L2_ONNX_DEGRADED")
                or (f.layer == "SAFETY_DEGRADED" and f.score < b_thr)
            ):
                continue
            # In strict/standard/permissive profiles, only categories listed in blocked_categories (or corroborated neural/L3/SESSION/SAFETY/FAIL-CLOSED hits) hard-block
            if (
                not blocked_cat_set
                or f.category in blocked_cat_set
                or l2_corroborated
                or f.layer
                in (
                    "L3_LLM",
                    "L3_FAIL_CLOSED",
                    "L2_ONNX_FAIL_CLOSED",
                    "SESSION",
                    "SAFETY_CLASSIFIER",
                )
                or (f.layer == "SAFETY_DEGRADED" and f.score >= b_thr)
                or (f.layer == "L2_EMBED" and self.config.routing.embed_only_action == "block")
                or (f.layer == "L2_ONNX" and self.config.routing.onnx_only_action == "block")
            ):
                blocking_score = max(blocking_score, f.score)
                blocking_findings.append(f)

        # Determine 3-Lane Routing Decision: BLOCK > QUARANTINE > PRIMARY
        strike_worthy = False

        if blocking_score >= b_thr:
            lane = IsolationLane.BLOCK
            top = max(blocking_findings or findings, key=lambda f: f.score)
            layer = top.layer
            reason = (
                f"内容隔离拦截（{top.category}，风险分 {blocking_score:.2f} ≥ {b_thr:.2f}）："
                f"{top.evidence or base.reason}（已本地阻断，零上游风险）"
            )
            # Strike gating: never burn a user's permanent strike counter on a single uncorroborated
            # prompt-injection neural hit or low-confidence signal! Require >=0.85 score PLUS
            # either multi-signal corroboration, obfuscation, safety classifier, or confirmed high-risk category.
            # Never penalize downstream tenant strike counters for an operator backend outage
            strong_hits = [
                f
                for f in blocking_findings
                if f.score >= 0.70 and f.category != "guard_backend_unavailable"
            ]
            distinct_rules = {f.rule_id for f in strong_hits if f.rule_id}
            distinct_layers = {f.layer for f in strong_hits}
            has_safety_hit = any(f.layer == "SAFETY_CLASSIFIER" for f in strong_hits)
            has_obf_hit = any(
                f.layer in ("L0", "L0+L1", "L0+RELAY_L1") for f in strong_hits
            )
            has_high_conf_cat = any(
                f.category in HIGH_CONFIDENCE_STRIKE_CATEGORIES for f in strong_hits
            )
            strike_worthy = blocking_score >= 0.85 and (
                len(distinct_rules) >= 2
                or len(distinct_layers) >= 2
                or has_safety_hit
                or has_obf_hit
                or has_high_conf_cat
            )
        elif force_quarantine_user or custom_force_quarantine or overall_score >= q_thr:
            lane = IsolationLane.QUARANTINE
            layer = (
                "USER_QUARANTINED"
                if force_quarantine_user and overall_score < q_thr
                else (max(findings, key=lambda f: f.score).layer if findings else "QUARANTINE")
            )
            if force_quarantine_user and overall_score < q_thr:
                reason = "当前用户 Key 处于违规降级观察期，流量已自动隔离至备用渠道（保护主号池）"
            elif overall_score >= b_thr:
                reason = (
                    f"单一 {layer} 信号高置信命中（风险分 {overall_score:.2f} ≥ {b_thr:.2f}），"
                    f"按策略分流至隔离备用池（HTTP 200 · 0 扣分）"
                )
            else:
                reason = (
                    f"命中灰区风控（风险分 {overall_score:.2f} ∈ [{q_thr:.2f}, {b_thr:.2f})），"
                    f"流量已自动隔离分流至备用/本地模型池"
                )
        else:
            lane = IsolationLane.PRIMARY
            if allowlist_matched:
                layer = "ALLOWLIST"
                reason = f"命中运维白名单豁免（{', '.join(allowlist_matched)}），放行至主通道"
            else:
                layer = "DLP" if base.dlp_redactions else "PASS"
                reason = "低风险正常流量，放行至主通道"

        categories = list(dict.fromkeys(k for k, sc in cat_scores.items() if sc >= 0.30))
        policy_refs = list(dict.fromkeys(f.policy_ref for f in findings if f.policy_ref))

        return ContentIsolationVerdict(
            lane=lane,
            flagged=(lane != IsolationLane.PRIMARY),
            blocked=(lane == IsolationLane.BLOCK),
            quarantined=(lane == IsolationLane.QUARANTINE),
            strike_worthy=strike_worthy,
            risk_score=round(overall_score, 4),
            categories=categories,
            category_scores={k: round(v, 4) for k, v in cat_scores.items()},
            layer_triggered=layer,
            reason=reason,
            sanitized_text=base.sanitized_text,
            dlp_redactions=base.dlp_redactions,
            obfuscation_flags=base.obfuscation_flags,
            decoded_payloads=base.decoded_payloads,
            policy_refs=policy_refs,
            allowlist_matched=allowlist_matched,
            degraded_layers=degraded_layers,
            session_cumulative_risk=session_cum,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
