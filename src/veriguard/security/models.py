"""Typed models for VeriGuard's multi-tier security, jailbreak, and MCP firewall engine."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SecurityAction(StrEnum):
    ALLOW = "allow"
    SANITIZE = "sanitize"
    REQUIRE_APPROVAL = "require_approval"
    BLOCK = "block"


class TrafficDirection(StrEnum):
    INGRESS = "ingress"
    EGRESS = "egress"
    TOOL_METADATA = "tool_metadata"


class ThreatFinding(BaseModel):
    category: str
    layer: str  # L0 | L1 | L2_ONNX | L2_EMBED | L3_LLM | SESSION
    score: float = Field(ge=0.0, le=1.0)
    rule_id: str = ""
    evidence: str = ""
    policy_ref: str = ""


class NormalizationResult(BaseModel):
    original: str
    normalized: str
    folded: str  # homoglyph + leetspeak + spaced-char folded view for matching
    decoded_segments: list[dict[str, str]] = Field(default_factory=list)
    obfuscation_flags: list[str] = Field(default_factory=list)
    invisible_char_count: int = 0
    tag_smuggling_text: str = ""
    obfuscation_score: float = 0.0


class SecurityVerdict(BaseModel):
    action: SecurityAction = SecurityAction.ALLOW
    blocked: bool = False
    risk_score: float = 0.0
    categories: list[str] = Field(default_factory=list)
    layer_triggered: str = "NONE"
    reason: str = ""
    sanitized_text: str = ""
    dlp_redactions: list[str] = Field(default_factory=list)
    obfuscation_flags: list[str] = Field(default_factory=list)
    decoded_payloads: list[dict[str, str]] = Field(default_factory=list)
    findings: list[ThreatFinding] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    session_cumulative_risk: float = 0.0
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
