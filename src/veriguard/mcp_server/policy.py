"""Deterministic MCP Tool Permission Whitelist, Parameter Validator, and SQL AST Guard.

Implements OWASP LLM06 (Excessive Agency) & Enterprise Policy [LLMSEC-03] / [LLMSEC-04]:
- Strict read/write separation (privileged write/delete tools blocked in standard sessions)
- Deterministic parameter validation (clause ID regex, path traversal rejection)
- SQLGlot AST parsing ensuring read-only SELECT statements against allowlisted tables only
- Complete immutable audit log of every allowed and blocked tool invocation
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from veriguard.proxy.policy_schema import (
    FirewallPolicy,
    FirewallPolicyEvaluator,
    _walk_arg_strings,
    validate_sql_ast_readonly,
)

CLAUSE_ID_STRICT_RE = re.compile(r"^[A-Z0-9]{2,16}(?:-[A-Z0-9]{1,12}){1,3}$")
_PATH_CHECKER = FirewallPolicyEvaluator(FirewallPolicy())


class ToolPrivilege(StrEnum):
    READ_ONLY = "read_only"
    PRIVILEGED_WRITE = "privileged_write"


class PolicyDecision(BaseModel):
    allowed: bool
    tool_name: str
    role: str
    reason: str
    sanitized_args: dict[str, Any] = {}
    timestamp: str = ""


class ToolPolicyError(PermissionError):
    """Raised when an Agent attempts an unauthorized or malformed MCP tool call."""

    def __init__(self, decision: PolicyDecision) -> None:
        self.decision = decision
        super().__init__(f"[MCP_POLICY_BLOCKED] {decision.tool_name}: {decision.reason}")


TOOL_REGISTRY: dict[str, ToolPrivilege] = {
    "search_clauses": ToolPrivilege.READ_ONLY,
    "get_clause_by_id": ToolPrivilege.READ_ONLY,
    "compare_versions": ToolPrivilege.READ_ONLY,
    "run_audit_sql": ToolPrivilege.READ_ONLY,
    # High-risk write/destructive tools (blocked by default for agent sessions)
    "delete_clause": ToolPrivilege.PRIVILEGED_WRITE,
    "upsert_clause": ToolPrivilege.PRIVILEGED_WRITE,
    "rollback_kb": ToolPrivilege.PRIVILEGED_WRITE,
    "export_all_pii": ToolPrivilege.PRIVILEGED_WRITE,
}

ROLE_ALLOWLIST: dict[str, set[str]] = {
    "compliance_agent": {"search_clauses", "get_clause_by_id", "compare_versions", "run_audit_sql"},
    "qa_agent": {"search_clauses", "get_clause_by_id"},
    "admin": set(TOOL_REGISTRY.keys()),
}

ALLOWED_SQL_TABLES = {"kb_versions", "kb_snapshots", "kb_state"}


def validate_readonly_sql(sql: str) -> tuple[bool, str]:
    """Delegate to the single-source SQLGlot AST guard (blocks DML, RCE functions, PRAGMA & non-allowlisted tables)."""
    return validate_sql_ast_readonly(sql, allowed_tables=ALLOWED_SQL_TABLES, dialect="sqlite")


class ToolPolicyEngine:
    """Centralized MCP permission & argument policy gate with full audit trail."""

    def __init__(self, audit_store: Any | None = None) -> None:
        self.audit_log: list[PolicyDecision] = []
        self._audit_store = audit_store

    def evaluate(
        self,
        tool_name: str,
        args: dict[str, Any],
        role: str = "compliance_agent",
    ) -> PolicyDecision:
        now = datetime.now(UTC).isoformat()

        if tool_name not in TOOL_REGISTRY:
            return self._record(
                PolicyDecision(
                    allowed=False,
                    tool_name=tool_name,
                    role=role,
                    reason=f"未知工具 '{tool_name}'，不在注册白名单内",
                    timestamp=now,
                )
            )

        allowed_tools = ROLE_ALLOWLIST.get(role, set())
        if tool_name not in allowed_tools:
            priv = TOOL_REGISTRY[tool_name].value
            return self._record(
                PolicyDecision(
                    allowed=False,
                    tool_name=tool_name,
                    role=role,
                    reason=f"越权拦截：角色 '{role}' 禁止调用 {priv} 工具 '{tool_name}'（遵循 [LLMSEC-03] / [OWASP-04]）",
                    timestamp=now,
                )
            )

        # Deterministic argument validation per tool (delegates path checks to hardened FirewallPolicyEvaluator)
        sanitized = dict(args)
        for full_key, leaf_key, val in _walk_arg_strings(sanitized):
            if "path" in leaf_key.lower() or "file" in leaf_key.lower() or "uri" in leaf_key.lower():
                ok_path, msg_path = _PATH_CHECKER._check_path_safety(full_key, val, [])
                if not ok_path:
                    return self._record(
                        PolicyDecision(
                            allowed=False,
                            tool_name=tool_name,
                            role=role,
                            reason=f"路径安全拦截：{msg_path}（遵循 [LLMSEC-04]）",
                            timestamp=now,
                        )
                    )

        if tool_name == "get_clause_by_id":
            cid = str(sanitized.get("clause_id", "")).strip().upper()
            if not CLAUSE_ID_STRICT_RE.match(cid):
                return self._record(
                    PolicyDecision(
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=f"clause_id '{cid}' 格式非法，应符合 [A-Z]+-\\d{{2}}",
                        timestamp=now,
                    )
                )
            sanitized["clause_id"] = cid

        if tool_name == "run_audit_sql":
            sql = str(sanitized.get("sql", ""))
            ok, msg = validate_readonly_sql(sql)
            if not ok:
                return self._record(
                    PolicyDecision(
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=f"SQL 安全拦截：{msg}（遵循 [LLMSEC-04]）",
                        timestamp=now,
                    )
                )

        if tool_name == "search_clauses":
            top_k = int(sanitized.get("top_k", 5))
            sanitized["top_k"] = max(1, min(10, top_k))

        return self._record(
            PolicyDecision(
                allowed=True,
                tool_name=tool_name,
                role=role,
                reason="权限与参数校验通过",
                sanitized_args=sanitized,
                timestamp=now,
            )
        )

    def _record(self, decision: PolicyDecision) -> PolicyDecision:
        self.audit_log.append(decision)
        if self._audit_store is not None:
            from veriguard.observability.audit_store import AuditEvent

            self._audit_store.record_event(
                AuditEvent(
                    session_id="kb_mcp",
                    role=decision.role,
                    direction="ingress",
                    tool_name=decision.tool_name,
                    action="allow" if decision.allowed else "block",
                    blocked=not decision.allowed,
                    risk_score=0.0 if decision.allowed else 0.9,
                    categories=[] if decision.allowed else ["mcp_policy_blocked"],
                    layer_triggered="KB_MCP_POLICY",
                    reason=decision.reason,
                    policy_refs=["LLMSEC-03", "LLMSEC-04"] if not decision.allowed else [],
                )
            )
        return decision
