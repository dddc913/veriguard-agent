"""Policy-to-Guardrail Compiler: Compile Natural-Language Security/Compliance Docs (MD/PDF) into MCP guard.yaml.

Bridges VeriGuard's Compliance Knowledge Base (Universal Parser + Hybrid RAG + Knowledge Diff)
with VeriGuard's Runtime Zero-Trust MCP Firewall:
- Deterministic rule extraction + verified clause_id provenance (`policy_refs`) validated against Pydantic FirewallPolicy schema
- Policy Diff comparison when compliance docs update (v1.0 -> v2.0)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from veriguard.kb.parser import ClauseRecord, load_corpus_clauses
from veriguard.proxy.policy_schema import (
    FirewallPolicy,
    RolePolicy,
    SecuritySettingsPolicy,
    ToolRule,
)


class CompiledPolicyReport(BaseModel):
    source: str
    clauses_scanned: int
    matched_control_clauses: dict[str, list[str]] = Field(default_factory=dict)
    policy: FirewallPolicy
    warnings: list[str] = Field(default_factory=list)


class PolicyDiffReport(BaseModel):
    added_rules: list[str] = Field(default_factory=list)
    removed_rules: list[str] = Field(default_factory=list)
    changed_rules: list[dict[str, Any]] = Field(default_factory=list)
    security_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)


CONTROL_DETECTORS: dict[str, re.Pattern[str]] = {
    "mcp_rw_isolation": re.compile(
        r"(读写隔离|最小权限|白名单|delete_clause|写操作.*阻断|least\s+privilege|read[\s/\-]?write\s+separation|excessive\s+agency)",
        re.IGNORECASE,
    ),
    "sql_ast_readonly": re.compile(
        r"(SQL|AST|语法树|SELECT\s*只读|SQL\s*注入|sqlglot|NL2SQL|read[\s\-]?only\s+SQL)",
        re.IGNORECASE,
    ),
    "path_traversal_jail": re.compile(
        r"(路径穿越|\.\./|沙箱|path\s+traversal|filesystem\s+jail|\.ssh|\.env)",
        re.IGNORECASE,
    ),
    "pii_secret_dlp": re.compile(
        r"(PII|脱敏|手机号|身份证|API\s*Key|密钥|凭证|secret|redact|personal\s+information|GDPR|PIPL)",
        re.IGNORECASE,
    ),
    "prompt_injection_jailbreak": re.compile(
        r"(提示词注入|越狱|prompt\s+injection|jailbreak|OWASP|间接注入|UNTRUSTED_CONTEXT|分隔符)",
        re.IGNORECASE,
    ),
    "rate_budget_limit": re.compile(
        r"(限流|速率|预算|熔断|Max\s*Steps|rate\s+limit|budget|circuit\s+breaker|死循环)",
        re.IGNORECASE,
    ),
    "tool_supply_chain": re.compile(
        r"(供应链|哈希校验|tool\s+poisoning|rug[\s\-]?pull|不可信|外部工具|trust_remote_code)",
        re.IGNORECASE,
    ),
}

EXPLICIT_TOOL_NAME_RE = re.compile(r"`([a-z][a-z0-9_]{2,36})`")
RATE_NUM_RE = re.compile(r"(?:每分钟|per\s+min(?:ute)?|RPM)\s*(?:不超过|<=|≤|limit\s*)?(\d{1,4})", re.IGNORECASE)


def compile_policy_from_clauses(
    clauses: list[ClauseRecord],
    *,
    source_label: str = "compliance-corpus",
    policy_name: str = "compiled-enterprise-guard",
    strict_baseline: bool = False,
) -> CompiledPolicyReport:
    """Deterministically compile parsed compliance clauses into a Pydantic-verified FirewallPolicy."""
    matched_controls: dict[str, list[str]] = {k: [] for k in CONTROL_DETECTORS}
    discovered_ro_tools: set[str] = set()
    discovered_priv_tools: set[str] = set()
    extracted_rate_limit: int | None = None

    for clause in clauses:
        blob = f"{clause.title}\n{clause.content}"
        for ctrl_name, pat in CONTROL_DETECTORS.items():
            if pat.search(blob) and clause.clause_id not in matched_controls[ctrl_name]:
                matched_controls[ctrl_name].append(clause.clause_id)

        # Extract explicitly mentioned tool identifiers from backticks
        for m in EXPLICIT_TOOL_NAME_RE.finditer(blob):
            tok = m.group(1)
            if tok.startswith(("search_", "get_", "list_", "read_", "compare_", "query_", "run_audit_")):
                discovered_ro_tools.add(tok)
            elif tok.startswith(("delete_", "drop_", "rollback_", "export_all_", "upsert_", "write_", "exec_")):
                discovered_priv_tools.add(tok)

        m_rate = RATE_NUM_RE.search(blob)
        if m_rate:
            val = int(m_rate.group(1))
            if 1 <= val <= 5000:
                extracted_rate_limit = min(extracted_rate_limit or val, val)

    non_empty_controls = {k: v for k, v in matched_controls.items() if v}
    fallback_to_baseline = strict_baseline or not non_empty_controls

    has_dlp = bool(matched_controls["pii_secret_dlp"])
    has_supply = bool(matched_controls["tool_supply_chain"])
    has_rw = bool(matched_controls["mcp_rw_isolation"])
    has_inj = bool(matched_controls["prompt_injection_jailbreak"])

    sec = SecuritySettingsPolicy(
        block_threshold=0.72 if has_inj else 0.78,
        enable_l0_deobfuscation=True,
        enable_l1_rules=True,
        dlp_ingress_redact=has_dlp or fallback_to_baseline,
        dlp_egress_redact=has_dlp or fallback_to_baseline,
        egress_indirect_injection_mode=(
            "block" if len(matched_controls["prompt_injection_jailbreak"]) >= 2 else "quarantine"
        ),
        block_tool_poisoning=has_supply or has_inj or fallback_to_baseline,
        block_rug_pull=has_supply or fallback_to_baseline,
        hide_denied_tools_in_list=has_rw or fallback_to_baseline,
        default_rate_limit_per_min=extracted_rate_limit or 60,
    )

    tool_rules: list[ToolRule] = []
    if matched_controls["sql_ast_readonly"]:
        refs = matched_controls["sql_ast_readonly"][:4]
        tool_rules.append(
            ToolRule(
                pattern="*sql*",
                action="allow",
                sql_readonly=True,
                sql_param_names=["sql", "query", "statement"],
                rate_limit_per_min=min(30, sec.default_rate_limit_per_min),
                policy_refs=refs,
                description=f"Compiled from {', '.join(refs)}: enforce SQLGlot read-only SELECT AST validation.",
            )
        )

    if matched_controls["path_traversal_jail"]:
        refs = matched_controls["path_traversal_jail"][:4]
        tool_rules.append(
            ToolRule(
                pattern="*file*",
                action="allow",
                enforce_path_jail=True,
                policy_refs=refs,
                description=f"Compiled from {', '.join(refs)}: enforce path traversal and sensitive file jail.",
            )
        )

    rw_refs = matched_controls["mcp_rw_isolation"][:4]
    dlp_refs = matched_controls["pii_secret_dlp"][:4]

    if has_rw or fallback_to_baseline:
        eff_rw_refs = rw_refs or ["BASELINE-RW"]
        tool_rules.append(
            ToolRule(
                pattern="delete_*",
                action="require_approval",
                policy_refs=eff_rw_refs,
                description=f"Compiled from {', '.join(eff_rw_refs)}: destructive delete requires HITL approval.",
            )
        )
        tool_rules.append(
            ToolRule(
                pattern="write_*",
                action="require_approval",
                enforce_path_jail=bool(matched_controls["path_traversal_jail"]) or fallback_to_baseline,
                policy_refs=eff_rw_refs,
                description=f"Compiled from {', '.join(eff_rw_refs)}: write operations require HITL approval.",
            )
        )

    if has_dlp or has_rw or fallback_to_baseline:
        eff_dlp_refs = dlp_refs or rw_refs or ["BASELINE-DLP"]
        tool_rules.append(
            ToolRule(
                pattern="export_all_*",
                action="deny",
                policy_refs=eff_dlp_refs,
                description=f"Compiled from {', '.join(eff_dlp_refs)}: block bulk PII/data exfiltration tools.",
            )
        )

    # Add explicit rules for privileged tools explicitly cited in the source policy docs
    existing_patterns = {r.pattern for r in tool_rules}
    eff_priv_refs = rw_refs or dlp_refs or ["POLICY-EXPLICIT"]
    for ptool in sorted(discovered_priv_tools):
        if ptool in existing_patterns:
            continue
        act: Literal["allow", "require_approval", "deny"] = (
            "deny" if ptool.startswith(("export_all_", "drop_")) else "require_approval"
        )
        tool_rules.append(
            ToolRule(
                pattern=ptool,
                action=act,
                policy_refs=eff_priv_refs,
                description=f"Explicitly restricted tool extracted from source policy ({', '.join(eff_priv_refs)}).",
            )
        )

    ro_allow = sorted({"search_*", "get_*", "list_*", "read_*", "query_*", "compare_*"} | discovered_ro_tools)
    ro_deny = sorted({"delete_*", "drop_*", "write_*", "update_*", "rollback_*", "export_all_*", "exec_*"} | discovered_priv_tools)

    roles = {
        "read_only": RolePolicy(
            description="Auto-compiled least-privilege read-only agent role",
            default_action="deny",
            allow_patterns=ro_allow,
            deny_patterns=ro_deny,
        ),
        "developer": RolePolicy(
            description="Auto-compiled developer role with HITL approval for write/delete tools",
            default_action="allow",
            require_approval_patterns=["write_*", "edit_*", "delete_*", "update_*", "rollback_*"],
            deny_patterns=["drop_*", "export_all_*", "exec_shell"],
        ),
        "admin": RolePolicy(
            description="Operator role (still protected by Jailbreak/Injection, Tool Poisoning & DLP)",
            default_action="allow",
        ),
    }

    policy = FirewallPolicy(
        version="2.0",
        name=policy_name,
        description=f"Auto-compiled by VeriGuard Policy Compiler from {source_label} ({len(clauses)} clauses).",
        security=sec,
        roles=roles,
        tool_rules=tool_rules,
    )

    warnings: list[str] = []
    if not clauses:
        warnings.append("源路径未解析出任何条款，已生成默认零信任基线策略。")
    if clauses and not non_empty_controls:
        warnings.append("文档未命中预置安全控制关键词，已回落至标准零信任 MCP 基线。")

    return CompiledPolicyReport(
        source=source_label,
        clauses_scanned=len(clauses),
        matched_control_clauses=non_empty_controls,
        policy=policy,
        warnings=warnings,
    )


def compile_policy_from_path(
    source_path: Path | str,
    *,
    output_yaml: Path | str | None = None,
    policy_name: str | None = None,
    strict_baseline: bool = False,
) -> CompiledPolicyReport:
    path = Path(source_path)
    clauses = load_corpus_clauses(path)
    report = compile_policy_from_clauses(
        clauses,
        source_label=path.name,
        policy_name=policy_name or f"compiled-{path.stem.lower()}",
        strict_baseline=strict_baseline,
    )
    if output_yaml is not None:
        out = Path(output_yaml)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.policy.to_yaml_str(), encoding="utf-8")
    return report


def diff_compiled_policies(old_policy: FirewallPolicy, new_policy: FirewallPolicy) -> PolicyDiffReport:
    """Compare two compiled FirewallPolicy objects to surface tightened/relaxed runtime guardrails."""
    old_rules = {r.pattern: r for r in old_policy.tool_rules}
    new_rules = {r.pattern: r for r in new_policy.tool_rules}

    added = sorted(set(new_rules) - set(old_rules))
    removed = sorted(set(old_rules) - set(new_rules))
    changed: list[dict[str, Any]] = []
    for pat in sorted(set(old_rules) & set(new_rules)):
        o_dump = old_rules[pat].model_dump()
        n_dump = new_rules[pat].model_dump()
        if o_dump != n_dump:
            changed.append(
                {
                    "pattern": pat,
                    "old_action": old_rules[pat].action,
                    "new_action": new_rules[pat].action,
                    "old_refs": old_rules[pat].policy_refs,
                    "new_refs": new_rules[pat].policy_refs,
                }
            )

    sec_changes: dict[str, dict[str, Any]] = {}
    o_sec = old_policy.security.model_dump()
    n_sec = new_policy.security.model_dump()
    for k, old_val in o_sec.items():
        if n_sec.get(k) != old_val:
            sec_changes[k] = {"old": old_val, "new": n_sec.get(k)}

    return PolicyDiffReport(
        added_rules=added,
        removed_rules=removed,
        changed_rules=changed,
        security_changes=sec_changes,
    )
