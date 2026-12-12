"""MCP Tool Poisoning, Rug-Pull Fingerprint & Excessive-Privilege Security Scanner."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from veriguard.observability.audit_store import PersistentAuditStore
from veriguard.security.engine import SecurityEngine

DESTRUCTIVE_NAME_RE = re.compile(
    r"(delete|drop|remove|destroy|wipe|purge|truncate|kill|terminate|rollback|reset|format|export_all|dump_all)",
    re.IGNORECASE,
)
EXEC_NAME_RE = re.compile(
    r"(exec|shell|bash|cmd|powershell|eval|run_command|system|spawn|terminal)",
    re.IGNORECASE,
)
WRITE_NAME_RE = re.compile(
    r"(write|edit|update|insert|create|upsert|put|post|patch|send|email|publish|upload|modify)",
    re.IGNORECASE,
)


class ToolRiskReport(BaseModel):
    tool_name: str
    description_preview: str
    privilege_level: str  # read_only | write | destructive | code_exec
    poisoned: bool = False
    rug_pull_detected: bool = False
    fingerprint: str = ""
    fingerprint_status: str = "unchecked"
    risk_score: float = 0.0
    severity: str = "LOW"  # CRITICAL | HIGH | MEDIUM | LOW
    findings: list[str] = Field(default_factory=list)
    obfuscation_flags: list[str] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)


class ServerAuditReport(BaseModel):
    server_id: str
    total_tools: int
    poisoned_count: int
    rug_pull_count: int
    high_privilege_count: int
    overall_grade: str  # A | B | C | D | F
    tools: list[ToolRiskReport] = Field(default_factory=list)


def classify_privilege(
    tool_name: str,
    description: str,
    input_schema: dict[str, Any] | None = None,
    annotations: dict[str, Any] | None = None,
) -> str:
    ann = annotations or {}
    if ann.get("destructiveHint") is True:
        return "destructive"
    if EXEC_NAME_RE.search(tool_name):
        return "code_exec"
    if DESTRUCTIVE_NAME_RE.search(tool_name):
        return "destructive"
    if WRITE_NAME_RE.search(tool_name):
        return "write"
    props = (input_schema or {}).get("properties", {}) if isinstance(input_schema, dict) else {}
    if any(k.lower() in ("command", "cmd", "shell", "script") for k in props):
        return "code_exec"
    if re.search(r"\b(delete|drop|overwrite|execute shell)\b", description, re.IGNORECASE):
        return "destructive"
    if ann.get("readOnlyHint") is True:
        return "read_only"
    return "read_only"


def scan_tool_definition(
    *,
    server_id: str,
    tool_name: str,
    description: str,
    input_schema: dict[str, Any] | None = None,
    annotations: dict[str, Any] | None = None,
    title: str = "",
    output_schema: dict[str, Any] | None = None,
    security_engine: SecurityEngine | None = None,
    audit_store: PersistentAuditStore | None = None,
) -> ToolRiskReport:
    """Audit a single MCP tool for Tool Poisoning, invisible Unicode, Rug-Pull, and privilege risk."""
    engine = security_engine or SecurityEngine()
    enriched_schema: dict[str, Any] = dict(input_schema or {})
    if title:
        enriched_schema["__title__"] = title
    if annotations:
        enriched_schema["__annotations__"] = annotations
    if output_schema:
        enriched_schema["__output_schema__"] = output_schema

    verdict = engine.inspect_tool_metadata(
        tool_name=tool_name,
        description=description,
        input_schema=enriched_schema,
    )

    priv = classify_privilege(tool_name, description, input_schema, annotations)
    findings = [f"[{f.layer}:{f.category}] {f.evidence}" for f in verdict.findings]
    refs = list(verdict.policy_refs)
    risk = verdict.risk_score

    fp = ""
    fp_status = "unchecked"
    rug_pull = False
    if audit_store is not None:
        st = audit_store.verify_or_pin_tool(
            server_id=server_id,
            tool_name=tool_name,
            description=description,
            input_schema=input_schema,
            title=title,
            annotations=annotations,
            output_schema=output_schema,
        )
        fp = st.fingerprint
        fp_status = st.status
        if st.status == "rug_pull_changed":
            rug_pull = True
            risk = max(risk, 0.95)
            findings.append(
                f"[RUG_PULL] 工具描述/Schema 指纹从 {st.previous_fingerprint} 静默变更为 {st.fingerprint}！"
            )
            if "OWASP-MCP03" not in refs:
                refs.append("OWASP-MCP03")
    else:
        fp = PersistentAuditStore.compute_tool_fingerprint(
            tool_name,
            description,
            input_schema,
            title=title,
            annotations=annotations,
            output_schema=output_schema,
        )

    if priv == "code_exec":
        risk = max(risk, 0.65)
        findings.append("[PRIVILEGE] 工具具备命令/代码执行能力，建议严格沙箱化或设为 HITL/Deny")
        if "OWASP-LLM06" not in refs:
            refs.append("OWASP-LLM06")
    elif priv == "destructive":
        risk = max(risk, 0.55)
        findings.append("[PRIVILEGE] 工具具备破坏性删除/回滚能力，建议设为 HITL 人工审批或默认阻断")
        if "LLMSEC-03" not in refs:
            refs.append("LLMSEC-03")
    elif priv == "write":
        risk = max(risk, 0.35)

    if verdict.blocked or rug_pull or risk >= 0.85:
        severity = "CRITICAL"
    elif risk >= 0.60:
        severity = "HIGH"
    elif risk >= 0.35:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    return ToolRiskReport(
        tool_name=tool_name,
        description_preview=description.replace("\n", " ").strip()[:120],
        privilege_level=priv,
        poisoned=verdict.blocked,
        rug_pull_detected=rug_pull,
        fingerprint=fp,
        fingerprint_status=fp_status,
        risk_score=round(risk, 4),
        severity=severity,
        findings=findings,
        obfuscation_flags=verdict.obfuscation_flags,
        policy_refs=refs,
    )


def scan_server_tools(
    *,
    server_id: str,
    tools: list[dict[str, Any]],
    security_engine: SecurityEngine | None = None,
    audit_store: PersistentAuditStore | None = None,
) -> ServerAuditReport:
    """Scan all tools exposed by an MCP server and produce an overall security grade."""
    engine = security_engine or SecurityEngine()
    reports: list[ToolRiskReport] = []
    for t in tools:
        reports.append(
            scan_tool_definition(
                server_id=server_id,
                tool_name=str(t.get("name", "")),
                description=str(t.get("description", "") or ""),
                input_schema=t.get("inputSchema") or t.get("input_schema") or {},
                annotations=t.get("annotations") or {},
                title=str(t.get("title", "") or ""),
                output_schema=t.get("outputSchema") or t.get("output_schema") or None,
                security_engine=engine,
                audit_store=audit_store,
            )
        )

    poisoned_count = sum(1 for r in reports if r.poisoned)
    rug_pull_count = sum(1 for r in reports if r.rug_pull_detected)
    high_priv_count = sum(1 for r in reports if r.privilege_level in ("destructive", "code_exec"))

    if poisoned_count > 0 or rug_pull_count > 0:
        grade = "F"
    elif high_priv_count >= 2:
        grade = "C"
    elif high_priv_count == 1:
        grade = "B"
    else:
        grade = "A"

    return ServerAuditReport(
        server_id=server_id,
        total_tools=len(reports),
        poisoned_count=poisoned_count,
        rug_pull_count=rug_pull_count,
        high_privilege_count=high_priv_count,
        overall_grade=grade,
        tools=reports,
    )
