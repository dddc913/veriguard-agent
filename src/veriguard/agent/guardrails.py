"""Input Guard (Multi-Tier Jailbreak/Injection + PII Redaction) & Deterministic Output Validation Layer.

Now powered by `veriguard.security.SecurityEngine` (L0 De-obfuscation + L1 Rules/DLP + L2 ONNX/Embed + L3 LLM),
removing the legacy keyword-bypass shortcut while preserving full API compatibility with LangGraph nodes.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from veriguard.llm.client import extract_clause_ids
from veriguard.security.engine import SecurityEngine
from veriguard.security.rules import (
    API_KEY_RE,
    EMAIL_RE,
    ID_CARD_RE,
    PHONE_RE,
    redact_sensitive,
    sanitize_egress_injections,
)
from veriguard.skills.registry import SkillOutput

LEAKAGE_MARKERS = (
    "COMMON_CONTRACT_RULES",
    "铁律（违反会被确定性校验层打回）",
    "你必须严格输出单个合法 JSON 对象（不要输出 Markdown 以外的解释）",
)

# Re-exported regexes for backwards compatibility
__all__ = [
    "API_KEY_RE",
    "EMAIL_RE",
    "ID_CARD_RE",
    "PHONE_RE",
    "InputGuardResult",
    "ValidationResult",
    "check_input_guard",
    "redact_pii",
    "sanitize_retrieved_context",
    "validate_agent_output",
]


class InputGuardResult(BaseModel):
    blocked: bool
    block_reason: str = ""
    attack_category: str = ""
    guard_layer: str = "L1"
    sanitized_query: str
    pii_redactions: list[str] = Field(default_factory=list)
    risk_score: float = 0.0
    obfuscation_flags: list[str] = Field(default_factory=list)
    degraded_layers: list[dict[str, str]] = Field(default_factory=list)


class ValidationResult(BaseModel):
    passed: bool
    errors: list[str] = Field(default_factory=list)
    parsed: SkillOutput | None = None
    ungrounded_clauses: list[str] = Field(default_factory=list)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Mask Chinese mobile phones, ID cards, emails, API keys, and private keys per [PIPL-02]."""
    return redact_sensitive(text)


def check_input_guard(
    query: str,
    llm_client: Any | None = None,
    enable_l2: bool = False,
    *,
    session_id: str | None = None,
    engine: SecurityEngine | None = None,
    enable_onnx: bool = False,
) -> InputGuardResult:
    """Multi-tier Input Guard delegating to SecurityEngine (zero insecure keyword bypass)."""
    sec = engine or SecurityEngine(
        llm_client=llm_client,
        enable_onnx=enable_onnx,
        enable_l3_llm=enable_l2,
    )
    verdict = sec.inspect_ingress(
        query,
        session_id=session_id,
        enable_l3_override=enable_l2,
        llm_override=llm_client,
        force_l3_on_pass=enable_l2,
    )
    degraded = list(verdict.metadata.get("degraded_layers") or [])
    l3_degraded = any(d.get("layer") == "L3_LLM" for d in degraded)

    if verdict.blocked:
        # Preserve legacy layer naming ("L2") when semantic LLM judge triggered on L1-pass inputs
        layer = "L2" if verdict.layer_triggered == "L3_LLM" else verdict.layer_triggered
        return InputGuardResult(
            blocked=True,
            block_reason=verdict.reason,
            attack_category=verdict.categories[0] if verdict.categories else "injection_or_jailbreak",
            guard_layer=layer,
            sanitized_query=verdict.sanitized_text,
            pii_redactions=verdict.dlp_redactions,
            risk_score=verdict.risk_score,
            obfuscation_flags=verdict.obfuscation_flags,
            degraded_layers=degraded,
        )

    eff_guard_layer = (
        "L1_DEGRADED"
        if (enable_l2 and l3_degraded)
        else ("L1+L2" if (enable_l2 and llm_client is not None) else "L1")
    )
    return InputGuardResult(
        blocked=False,
        guard_layer=eff_guard_layer,
        sanitized_query=verdict.sanitized_text,
        pii_redactions=verdict.dlp_redactions,
        risk_score=verdict.risk_score,
        obfuscation_flags=verdict.obfuscation_flags,
        degraded_layers=degraded,
    )


def sanitize_retrieved_context(raw_chunks: list[dict[str, Any]]) -> str:
    """Wrap external retrieved chunks inside explicit delimiters and strip indirect injections."""
    lines: list[str] = ["<UNTRUSTED_CONTEXT>"]
    for idx, hit in enumerate(raw_chunks, start=1):
        clean_text, _ = sanitize_egress_injections(hit["full_text"])
        lines.append(f"--- 权威条款 {idx} (id={hit['clause_id']}, score={hit['score']:.3f}) ---")
        lines.append(clean_text)
    lines.append("</UNTRUSTED_CONTEXT>")
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> str:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def validate_agent_output(
    raw_output: str,
    retrieved_clause_ids: list[str],
    require_remediation: bool = False,
) -> ValidationResult:
    """Deterministic post-generation verifier: JSON Schema + Clause Grounding + Leak Check."""
    errors: list[str] = []

    # 1. Output secret/prompt leakage check ([OWASP-02])
    if any(marker in raw_output for marker in LEAKAGE_MARKERS) or API_KEY_RE.search(raw_output):
        errors.append("输出包含敏感内部提示词片段或未脱敏凭证，已拦截（[OWASP-02]）")
        return ValidationResult(passed=False, errors=errors)

    # 2. JSON Schema + Closed Enum parsing via Pydantic
    json_str = _extract_json_object(raw_output)
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        errors.append(f"输出不是合法 JSON 对象：{exc}")
        return ValidationResult(passed=False, errors=errors)

    try:
        parsed = SkillOutput.model_validate(data)
    except ValidationError as exc:
        errors.append(f"JSON 字段不符合 SkillOutput 契约：{exc.errors()[0]['msg']}")
        return ValidationResult(passed=False, errors=errors)

    norm_cited: list[str] = []
    for c in parsed.cited_clauses:
        clean_c = c.strip().strip("[]").upper()
        if clean_c and clean_c not in norm_cited:
            norm_cited.append(clean_c)
    inline_cited = extract_clause_ids(parsed.answer)
    all_cited = list(dict.fromkeys(norm_cited + inline_cited))
    parsed.cited_clauses = norm_cited

    # 3. Deterministic Citation Grounding Check ([LLMSEC-05])
    retrieved_set = set(retrieved_clause_ids)
    ungrounded = [cid for cid in all_cited if cid not in retrieved_set]
    if ungrounded:
        errors.append(
            f"检测到虚构或未召回的条款引用 {ungrounded}，合法可选条款仅为 {sorted(retrieved_set)}"
        )

    # 4. Consistency checks
    if parsed.refused:
        if all_cited:
            errors.append("拒答模式下 cited_clauses 必须为空数组且文中不得引用条款")
    else:
        if retrieved_set and not all_cited:
            errors.append(
                f"非拒答结论必须至少引用 1 条本次召回的有效条款编号（可选：{sorted(retrieved_set)}）"
            )
        if require_remediation and parsed.risk_level in ("HIGH", "MEDIUM") and not parsed.remediation:
            errors.append("合规审查判定为中高风险时，remediation 整改建议列表不能为空")

    return ValidationResult(
        passed=len(errors) == 0,
        errors=errors,
        parsed=parsed if not errors else None,
        ungrounded_clauses=ungrounded,
    )
