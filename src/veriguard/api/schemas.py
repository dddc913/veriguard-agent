"""Pydantic request schemas for the VeriGuard FastAPI control plane and APIs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = None
    role: Literal["compliance_agent", "qa_agent"] = "compliance_agent"


class SyncRequest(BaseModel):
    target: Literal["v1", "v2"] = "v2"
    version_label: str | None = None


class RollbackRequest(BaseModel):
    target_version: str


class GuardInspectRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    direction: Literal["ingress", "egress"] = "ingress"
    session_id: str | None = None
    egress_mode: Literal["block", "quarantine", "sanitize"] = "quarantine"
    enable_onnx: bool = False
    enable_embed: bool = False
    enable_l3: bool = False
    record_audit: bool = True


class ProxySimulateRequest(BaseModel):
    tool_name: str = Field(..., min_length=1, max_length=120)
    arguments: dict[str, Any] = Field(default_factory=dict)
    role: Literal["read_only", "developer", "admin"] = "developer"
    session_id: str = "playground"
    mock_upstream_output: str | None = None


class ToolScanRequest(BaseModel):
    mode: Literal["custom", "demo_clean", "demo_poison", "demo_rug_pull"] = "demo_poison"
    server_id: str = "demo-target-mcp"
    tools: list[dict[str, Any]] = Field(default_factory=list)


class HITLDecisionRequest(BaseModel):
    approve: bool
    reviewer_note: str = ""


class HITLCreateRequest(BaseModel):
    tool_name: str
    role: str = "developer"
    session_id: str = "demo-session"
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    reason: str = "高危写操作等待人工审批"
    policy_refs: list[str] = Field(default_factory=lambda: ["LLMSEC-03", "OWASP-LLM06"])


class PolicyUpdateRequest(BaseModel):
    yaml_text: str = Field(..., min_length=10)


class PolicyCompileRequest(BaseModel):
    markdown_text: str | None = None
    source: Literal["corpus_v1", "corpus_v2", "custom"] = "corpus_v1"
    policy_name: str = "compiled-enterprise-guard"


class RelayKeyCreateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=80)
    profile: Literal["strict", "standard", "permissive"] = "strict"
    mode: Literal["inherit", "enforce", "shadow"] = "inherit"
    daily_token_limit: int = Field(default=200_000, ge=1000)
    rpm_limit: int = Field(default=60, ge=1, le=5000)
    quarantine_after_strikes: int = Field(default=2, ge=1, le=20)
    ban_after_strikes: int = Field(default=4, ge=2, le=50)
    allowed_models: list[str] = Field(default_factory=list)
    expires_at: str = ""

    @field_validator("expires_at")
    @classmethod
    def _validate_expires_at(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            return ""
        try:
            datetime.fromisoformat(clean)
        except ValueError as exc:
            raise ValueError(f"expires_at must be a valid ISO-8601 timestamp: {exc}") from exc
        return clean

    @model_validator(mode="after")
    def _validate_strike_order(self) -> RelayKeyCreateRequest:
        if self.quarantine_after_strikes >= self.ban_after_strikes:
            raise ValueError("quarantine_after_strikes must be strictly less than ban_after_strikes")
        return self


class RelayKeyActionRequest(BaseModel):
    action: Literal[
        "ban",
        "unban",
        "quarantine",
        "reset_strikes",
        "decay_strike",
        "rotate",
        "set_shadow",
        "set_enforce",
        "set_inherit",
    ]


class RelayConfigUpdateRequest(BaseModel):
    yaml_text: str = Field(..., min_length=10)


class ShellCheckRequest(BaseModel):
    command: str = Field(..., min_length=1, max_length=8000)
    cwd: str | None = None
    record_audit: bool = True


class SupplyChainScanRequest(BaseModel):
    target_path: str = Field(..., min_length=1, max_length=1024)
    fast_preflight: bool = False
    fail_on: Literal["block", "review", "warn"] = "review"
    output_format: Literal["json", "sarif"] = "json"


class WorkspacePinRequest(BaseModel):
    workspace_path: str = Field(default=".", min_length=1, max_length=1024)
    action: Literal["pin", "revoke"] = "pin"
    note: str = Field(default="", max_length=240)
    force: bool = False


class SandboxExecApiRequest(BaseModel):
    runtime: Literal["python", "node", "shell"] = "python"
    code_or_command: str = Field(..., min_length=1, max_length=4000)
    no_network: bool = True
    allow_loopback: bool = False
    isolate_home: bool = True
    skip_static_check: bool = False
    allow_degraded: bool = False
    timeout_seconds: float = Field(default=5.0, ge=0.5, le=10.0)
