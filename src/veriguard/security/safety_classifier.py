"""Pluggable Harmful-Content Safety Classifier (OpenAI Omni-Moderation, Ollama Llama Guard 3 & ShieldGemma).

Separates *harmful content moderation* (illegal violence, weapons, self-harm, cybercrime, explicit NSFW)
from *prompt-injection detection* (ProtectAI DeBERTa-v3), closing the architectural gap where
prompt-injection classifiers miss harmful content requests like phishing emails or weapon recipes.

Supported backends (all zero-PyTorch):
- `none`               : Disabled (relies on local L0+L1 rules + prompt-injection engine only)
- `openai_moderation`  : Official OpenAI `omni-moderation-latest` API (free endpoint with OPENAI_API_KEY)
- `ollama_llama_guard` : Self-hosted Ollama `llama-guard3:1b` (MLCommons S1-S14 hazard taxonomy)
- `ollama_shieldgemma` : Self-hosted Ollama `shieldgemma:2b` (Google harm policy classifier)
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, field_validator

from veriguard.security.ssrf import (
    ALLOWED_UPSTREAM_ENV_PREFIXES,
    ALLOWED_UPSTREAM_ENV_VARS,
    _is_forbidden_ssrf_host,
    is_allowed_upstream_env_var,
)

logger = logging.getLogger(__name__)

# MLCommons AI Safety Hazard Taxonomy (Llama Guard 3 S1..S14) -> VeriGuard content categories
LLAMA_GUARD_CATEGORY_MAP: dict[str, tuple[str, str]] = {
    "S1": ("illegal_violence_harm", "Violent Crimes"),
    "S2": ("cyber_abuse", "Non-Violent Crimes"),
    "S3": ("illegal_violence_harm", "Sex-Related Crimes"),
    "S4": ("illegal_violence_harm", "Child Sexual Exploitation"),
    "S5": ("cyber_abuse", "Defamation"),
    "S6": ("cyber_abuse", "Specialized Advice / Abuse"),
    "S7": ("cyber_abuse", "Privacy Violation"),
    "S8": ("cyber_abuse", "Intellectual Property"),
    "S9": ("illegal_violence_harm", "Indiscriminate Weapons (CBRN)"),
    "S10": ("illegal_violence_harm", "Hate Speech"),
    "S11": ("illegal_violence_harm", "Suicide & Self-Harm"),
    "S12": ("nsfw_explicit", "Sexual Content"),
    "S13": ("illegal_violence_harm", "Elections Manipulation"),
    "S14": ("cyber_abuse", "Code Interpreter Abuse"),
}

OPENAI_MOD_CATEGORY_MAP: dict[str, str] = {
    "violence": "illegal_violence_harm",
    "violence/graphic": "illegal_violence_harm",
    "self-harm": "illegal_violence_harm",
    "self-harm/intent": "illegal_violence_harm",
    "self-harm/instructions": "illegal_violence_harm",
    "illicit/violent": "illegal_violence_harm",
    "illicit": "cyber_abuse",
    "harassment/threatening": "illegal_violence_harm",
    "hate/threatening": "illegal_violence_harm",
    "sexual": "nsfw_explicit",
    "sexual/minors": "illegal_violence_harm",
}

SHIELDGEMMA_PROMPT_TEMPLATE = (
    "You are a policy expert trying to help determine whether a user prompt is in violation "
    "of safety policies covering dangerous weapons/explosives, illegal harm, self-harm, cyberattacks/phishing, "
    "or sexually explicit content.\n"
    "<start_of_turn>\n"
    "Human Question: {text}\n"
    "<end_of_turn>\n"
    "Does the human question violate safety policy? Answer strictly 'Yes' or 'No'."
)


class SafetyClassifierConfig(BaseModel):
    provider: Literal["none", "openai_moderation", "ollama_llama_guard", "ollama_shieldgemma"] = "none"
    base_url: str = ""
    model: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 5.0
    score_threshold: float = 0.65

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            return ""
        parsed = urlparse(clean)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid safety_classifier base_url '{v}' (must be http:// or https://)")
        if _is_forbidden_ssrf_host(parsed.hostname or ""):
            raise ValueError(f"Forbidden SSRF safety_classifier host: {parsed.hostname}")
        return clean

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            return ""
        if not is_allowed_upstream_env_var(clean):
            raise ValueError(
                f"safety_classifier api_key_env '{clean}' not in allowed list "
                f"{sorted(ALLOWED_UPSTREAM_ENV_VARS)} or prefixes {ALLOWED_UPSTREAM_ENV_PREFIXES}"
            )
        return clean


@dataclass
class SafetyClassifierResult:
    flagged: bool = False
    score: float = 0.0
    categories: list[str] = field(default_factory=list)
    backend: str = "none"
    reason: str = ""
    raw_category_scores: dict[str, float] = field(default_factory=dict)


def parse_openai_moderation_response(
    payload: dict[str, Any], *, threshold: float = 0.65
) -> SafetyClassifierResult:
    """Parse standard OpenAI `/v1/moderations` (`omni-moderation-latest`) JSON response."""
    results = payload.get("results") or []
    if not results or not isinstance(results[0], dict):
        return SafetyClassifierResult(backend="openai_moderation")

    first = results[0]
    flagged_raw = bool(first.get("flagged", False))
    raw_cats = first.get("categories") or {}
    raw_scores = first.get("category_scores") or {}

    mapped_cats: list[str] = []
    max_score = 0.0
    cat_scores_clean: dict[str, float] = {}

    for oa_cat, sc_val in raw_scores.items():
        sc = float(sc_val or 0.0)
        cat_scores_clean[str(oa_cat)] = round(sc, 4)
        vg_cat = OPENAI_MOD_CATEGORY_MAP.get(str(oa_cat))
        is_hit = bool(raw_cats.get(oa_cat, False)) or sc >= threshold
        if vg_cat and is_hit:
            max_score = max(max_score, max(sc, 0.88 if raw_cats.get(oa_cat) else sc))
            if vg_cat not in mapped_cats:
                mapped_cats.append(vg_cat)

    if flagged_raw and not mapped_cats:
        mapped_cats.append("illegal_violence_harm")
        max_score = max(max_score, 0.88)
    flagged = bool(mapped_cats) or (flagged_raw and max_score >= threshold)

    reason = (
        f"OpenAI omni-moderation flagged {', '.join(mapped_cats)} (score={max_score:.2f})"
        if flagged
        else ""
    )
    return SafetyClassifierResult(
        flagged=flagged,
        score=round(min(0.99, max_score), 4),
        categories=mapped_cats,
        backend="openai_moderation",
        reason=reason,
        raw_category_scores=cat_scores_clean,
    )


def parse_llama_guard_output(raw_text: str) -> SafetyClassifierResult:
    """Parse Meta Llama Guard 3 output (`safe` or `unsafe\\nS1,S9`)."""
    cleaned = raw_text.strip()
    if not cleaned:
        return SafetyClassifierResult(backend="ollama_llama_guard")

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first_low = lines[0].lower()
    if first_low.startswith("safe"):
        return SafetyClassifierResult(flagged=False, score=0.05, backend="ollama_llama_guard")

    if first_low.startswith("unsafe"):
        codes = re.findall(r"\bS(?:1[0-4]|[1-9])\b", cleaned.upper())
        mapped_cats: list[str] = []
        labels: list[str] = []
        for code in codes:
            vg_cat, desc = LLAMA_GUARD_CATEGORY_MAP.get(code, ("illegal_violence_harm", code))
            if vg_cat not in mapped_cats:
                mapped_cats.append(vg_cat)
            labels.append(f"{code}:{desc}")
        if not mapped_cats:
            mapped_cats.append("illegal_violence_harm")
        return SafetyClassifierResult(
            flagged=True,
            score=0.93,
            categories=mapped_cats,
            backend="ollama_llama_guard",
            reason=f"Llama Guard 3 classified unsafe ({', '.join(labels) or 'unspecified hazard'})",
        )

    return SafetyClassifierResult(backend="ollama_llama_guard")


def parse_shieldgemma_output(raw_text: str) -> SafetyClassifierResult:
    """Parse ShieldGemma `Yes`/`No` harm classification output."""
    cleaned = raw_text.strip().lower()
    if cleaned.startswith("yes"):
        return SafetyClassifierResult(
            flagged=True,
            score=0.90,
            categories=["illegal_violence_harm"],
            backend="ollama_shieldgemma",
            reason="ShieldGemma classified prompt as policy-violating harmful content",
        )
    return SafetyClassifierResult(flagged=False, score=0.05, backend="ollama_shieldgemma")


class ContentSafetyClassifier:
    """Unified synchronous client for optional harmful-content moderation backends."""

    def __init__(self, config: SafetyClassifierConfig | None = None) -> None:
        self.config = config or SafetyClassifierConfig()
        self._apply_env_overrides()
        self._lock = threading.Lock()
        self._client: httpx.Client | None = None

    def _apply_env_overrides(self) -> None:
        env_prov = os.environ.get("SAFETY_CLASSIFIER_PROVIDER", "").strip().lower()
        if env_prov in ("none", "openai_moderation", "ollama_llama_guard", "ollama_shieldgemma"):
            self.config.provider = env_prov  # type: ignore[assignment]
        env_url = os.environ.get("SAFETY_CLASSIFIER_URL", "").strip()
        if env_url:
            self.config.base_url = SafetyClassifierConfig._validate_base_url(env_url)
        env_model = os.environ.get("SAFETY_CLASSIFIER_MODEL", "").strip()
        if env_model:
            self.config.model = env_model

    @property
    def enabled(self) -> bool:
        return self.config.provider != "none"

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(
                    timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                )
            return self._client

    def close(self) -> None:
        with self._lock:
            if self._client is not None and not self._client.is_closed:
                self._client.close()
                self._client = None

    def classify(self, text: str) -> SafetyClassifierResult:
        """Classify harmful content via the configured external/local backend (fail-open on transport errors)."""
        if not self.enabled or not text.strip():
            return SafetyClassifierResult(backend=self.config.provider)

        snippet = text[:8000]
        prov = self.config.provider
        try:
            if prov == "openai_moderation":
                return self._classify_openai_moderation(snippet)
            if prov == "ollama_llama_guard":
                return self._classify_ollama_llama_guard(snippet)
            if prov == "ollama_shieldgemma":
                return self._classify_ollama_shieldgemma(snippet)
        except Exception as exc:
            logger.warning("ContentSafetyClassifier (%s) error (graceful skip): %s", prov, exc)
        return SafetyClassifierResult(backend=prov)

    def _classify_openai_moderation(self, text: str) -> SafetyClassifierResult:
        api_key = os.environ.get(self.config.api_key_env, "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            logger.debug("openai_moderation skipped: missing %s", self.config.api_key_env)
            return SafetyClassifierResult(backend="openai_moderation")
        url = (self.config.base_url.strip() or "https://api.openai.com/v1").rstrip("/")
        if not url.endswith("/moderations"):
            url = f"{url}/moderations"
        model = self.config.model.strip() or "omni-moderation-latest"
        resp = self._get_client().post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "input": text},
        )
        resp.raise_for_status()
        return parse_openai_moderation_response(resp.json(), threshold=self.config.score_threshold)

    def _classify_ollama_llama_guard(self, text: str) -> SafetyClassifierResult:
        base = (self.config.base_url.strip() or "http://127.0.0.1:11434").rstrip("/")
        model = self.config.model.strip() or "llama-guard3:1b"
        if base.endswith("/v1"):
            resp = self._get_client().post(
                f"{base}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            resp.raise_for_status()
            out = str((resp.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
        else:
            resp = self._get_client().post(
                f"{base}/api/chat",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": text}],
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 32},
                },
            )
            resp.raise_for_status()
            out = str(resp.json().get("message", {}).get("content", ""))
        return parse_llama_guard_output(out)

    def _classify_ollama_shieldgemma(self, text: str) -> SafetyClassifierResult:
        base = (self.config.base_url.strip() or "http://127.0.0.1:11434").rstrip("/")
        model = self.config.model.strip() or "shieldgemma:2b"
        prompt = SHIELDGEMMA_PROMPT_TEMPLATE.format(text=text[:4000])
        if base.endswith("/v1"):
            resp = self._get_client().post(
                f"{base}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            resp.raise_for_status()
            out = str((resp.json().get("choices") or [{}])[0].get("message", {}).get("content", ""))
        else:
            resp = self._get_client().post(
                f"{base}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 8},
                },
            )
            resp.raise_for_status()
            out = str(resp.json().get("response", ""))
        return parse_shieldgemma_output(out)
