"""Declarative YAML Policy-as-Code Schema & Deterministic Firewall Rule Evaluator for MCP Proxy."""

from __future__ import annotations

import fnmatch
import posixpath
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote

import sqlglot
import yaml
from pydantic import BaseModel, Field
from sqlglot import exp

from veriguard.security.models import SecurityAction

# Dangerous SQL functions capable of RCE, dynamic SQL, DoS, file read/write, config exfil, or SSRF inside SELECT
FORBIDDEN_SQL_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "sqlite_load_extension",
        "fts3_tokenizer",
        "readfile",
        "writefile",
        "edit",
        "zeroblob",
        "randomblob",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_ls_logdir",
        "pg_ls_waldir",
        "pg_ls_tmpdir",
        "pg_ls_archive_statusdir",
        "pg_stat_file",
        "pg_sleep",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "query_to_xml",
        "query_to_xml_and_xmlschema",
        "database_to_xml",
        "database_to_xml_and_xmlschema",
        "schema_to_xml",
        "schema_to_xml_and_xmlschema",
        "table_to_xml",
        "table_to_xml_and_xmlschema",
        "lo_import",
        "lo_export",
        "lo_from_bytea",
        "lo_get",
        "lo_put",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "current_setting",
        "set_config",
        "load_file",
        "sys_exec",
        "sys_eval",
        "xp_cmdshell",
        "sp_oacreate",
    }
)

# System catalog / credential tables blocked by default unless explicitly allowlisted
FORBIDDEN_SYSTEM_TABLES: frozenset[str] = frozenset(
    {
        "sqlite_master",
        "sqlite_temp_master",
        "sqlite_schema",
        "sqlite_temp_schema",
        "sqlite_dbpage",
        "sqlite_dbdata",
        "sqlite_stmt",
        "pg_shadow",
        "pg_authid",
        "pg_user",
        "pg_roles",
        "pg_class",
        "pg_settings",
        "pg_hba_file_rules",
        "pg_file_settings",
        "pg_stat_activity",
        "pg_catalog",
        "information_schema",
        "mysql.user",
        "sys.sql_logins",
    }
)

FORBIDDEN_SYSTEM_TABLE_PREFIXES: tuple[str, ...] = ("pg_", "sqlite_")

BENIGN_SCHEMA_PREFIXES: frozenset[str] = frozenset({"main", "public"})

# OS sensitive absolute directories, UNC/extended Windows paths, K8s/Docker secrets, home dotfiles & VeriGuard DB
SENSITIVE_SYSTEM_PATH_RE = re.compile(
    r"(?i)("
    r"^/(?:etc|proc|sys|root|run|dev|var/run|private/etc|windows|programdata|system32)(?:/|$)"
    r"|^[a-z]:/(?:windows|programdata|system32)(?:/|$)"
    r"|^//[^/]+/"
    r"|^//\?/"
    r"|^~(?:/|$)"
    r"|^/(?:home|users)/[^/]+/\."
    r"|^[a-z]:/users/[^/]+/(?:\.|appdata/(?:roaming|local)/(?:ssh|aws|kube|gcloud|docker|claude|cursor))"
    r"|(?:^|/)veriguard\.db(?:-(?:wal|shm|journal))?$"
    r")"
)

PATH_PARAM_KEY_RE = re.compile(
    r"(?:^|[._\[\]])(path|paths|file|files|filepath|filename|dir|dirs|directory|folder|uri|uris|src|dst|source_path|dest_path|target_path)(?:$|[._\[\]])",
    re.IGNORECASE,
)

# Non-path payload keys skipped when a tool rule sets enforce_path_jail=True (prevents false positives on file contents)
NON_PATH_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "content",
        "contents",
        "body",
        "text",
        "data",
        "message",
        "summary",
        "notes",
        "description",
        "sql",
        "query",
        "statement",
        "encoding",
        "mode",
        "format",
        "mime_type",
    }
)


def _walk_arg_strings(value: Any, key_path: str = "") -> list[tuple[str, str, str]]:
    """Recursively yield (full_path, leaf_key, string_value) across nested dicts & lists."""
    out: list[tuple[str, str, str]] = []
    if isinstance(value, str):
        leaf = key_path.split(".")[-1].split("[")[0]
        out.append((key_path or "arg", leaf or "arg", value))
    elif isinstance(value, dict):
        for k, v in value.items():
            sub = f"{key_path}.{k}" if key_path else str(k)
            out.extend(_walk_arg_strings(v, sub))
    elif isinstance(value, list):
        for idx, v in enumerate(value):
            out.extend(_walk_arg_strings(v, f"{key_path}[{idx}]"))
    return out


class SecuritySettingsPolicy(BaseModel):
    block_threshold: float = Field(default=0.75, ge=0.1, le=1.0)
    enable_l0_deobfuscation: bool = True
    enable_l1_rules: bool = True
    enable_l2_onnx: bool = False
    enable_l2_embedding: bool = False
    enable_l3_llm: bool = False
    dlp_ingress_redact: bool = True
    dlp_egress_redact: bool = True
    egress_indirect_injection_mode: Literal["block", "quarantine", "sanitize"] = "quarantine"
    block_tool_poisoning: bool = True
    block_rug_pull: bool = True
    hide_denied_tools_in_list: bool = True
    default_action: Literal["allow", "require_approval", "deny"] = "allow"
    default_rate_limit_per_min: int = Field(default=60, ge=1, le=10000)
    blocked_path_patterns: list[str] = Field(
        default_factory=lambda: [
            r"\.\.",
            r"(?i)(/etc/passwd|/etc/shadow|\.ssh|id_rsa|\.aws/credentials|\.env\b|mcp\.json)",
        ]
    )


class RolePolicy(BaseModel):
    description: str = ""
    default_action: Literal["allow", "require_approval", "deny"] = "allow"
    allow_patterns: list[str] = Field(default_factory=list)
    require_approval_patterns: list[str] = Field(default_factory=list)
    deny_patterns: list[str] = Field(default_factory=list)


class ToolRule(BaseModel):
    pattern: str
    action: Literal["allow", "require_approval", "deny"] = "allow"
    sql_readonly: bool = False
    sql_dialect: str = "sqlite"
    sql_param_names: list[str] = Field(default_factory=lambda: ["sql", "query", "statement"])
    allowed_tables: list[str] = Field(default_factory=list)
    enforce_path_jail: bool = False
    allowed_roots: list[str] = Field(default_factory=list)
    blocked_arg_regexes: dict[str, str] = Field(default_factory=dict)
    dlp_ingress_redact: bool | None = None  # Per-tool override (e.g. false for lookup_by_email)
    rate_limit_per_min: int | None = None
    policy_refs: list[str] = Field(default_factory=list)
    description: str = ""


class ToolFirewallDecision(BaseModel):
    action: SecurityAction
    allowed: bool
    requires_approval: bool = False
    tool_name: str
    role: str
    reason: str
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    policy_refs: list[str] = Field(default_factory=list)
    matched_rule: str = ""


def validate_sql_ast_readonly(
    sql: str,
    allowed_tables: set[str] | None = None,
    *,
    dialect: str = "sqlite",
) -> tuple[bool, str]:
    """Deterministic SQLGlot AST verification allowing only safe read-only SELECT / UNION / INTERSECT / EXCEPT queries."""
    stripped = sql.strip()
    if not stripped:
        return False, "SQL 语句为空"
    try:
        statements = sqlglot.parse(stripped, read=dialect)
    except Exception as exc:
        return False, f"SQL AST 解析失败: {exc}"

    if len(statements) != 1 or statements[0] is None:
        return False, "禁止执行多条拼接 SQL 语句"

    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return False, f"仅允许只读 SELECT 查询，拒绝语句类型: {type(tree).__name__}"

    forbidden = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Alter,
        exp.Create,
        exp.Command,
        exp.Pragma,
        exp.Into,
    )
    for node_cls in forbidden:
        if tree.find(node_cls) is not None:
            return False, f"SQL 中包含禁止的写/导出/管理节点: {node_cls.__name__}"

    # Block dangerous RCE / file-read / DoS / dynamic-SQL / pragma_* functions anywhere in the AST
    for fn in tree.find_all((exp.Anonymous, exp.Func)):
        fn_name = (
            fn.name.lower()
            if isinstance(fn, exp.Anonymous)
            else str(fn.sql_name() if hasattr(fn, "sql_name") else fn.key).lower()
        )
        if fn_name in FORBIDDEN_SQL_FUNCTIONS or fn_name.startswith("pragma_"):
            return False, f"SQL 包含高危危险函数（可致 RCE/动态执行/DoS/元数据泄露）: {fn_name}()"

    # Collect CTE alias names so benign CTEs like `WITH r AS (SELECT * FROM t) SELECT * FROM r` pass cleanly
    cte_names = {
        cte.alias.lower()
        for cte in tree.find_all(exp.CTE)
        if getattr(cte, "alias", None)
    }

    table_refs: set[str] = set()
    qualified_refs: set[str] = set()
    for tbl in tree.find_all(exp.Table):
        if tbl.name:
            t_low = tbl.name.lower()
            if t_low.startswith("pragma_"):
                return False, f"禁止调用 SQLite PRAGMA 表值函数: {t_low}"
            is_sys = (
                t_low in FORBIDDEN_SYSTEM_TABLES
                or t_low.startswith(FORBIDDEN_SYSTEM_TABLE_PREFIXES)
            )
            if t_low in cte_names and not tbl.db and not is_sys:
                continue
            table_refs.add(t_low)
            if tbl.db:
                db_low = tbl.db.lower()
                qualified_refs.add(f"{db_low}.{t_low}")
                if db_low not in BENIGN_SCHEMA_PREFIXES:
                    table_refs.add(db_low)

    allow_low = {t.lower() for t in allowed_tables} if allowed_tables else set()
    if allow_low:
        if not table_refs:
            return False, "SQL 未指定有效数据表"
        disallowed = {t for t in table_refs if t not in allow_low}
        if disallowed:
            return False, f"访问未授权数据表: {sorted(disallowed)}（仅允许 {sorted(allow_low)}）"
    else:
        hit_sys = ((table_refs | qualified_refs) & FORBIDDEN_SYSTEM_TABLES) | {
            t for t in table_refs if t.startswith(FORBIDDEN_SYSTEM_TABLE_PREFIXES)
        }
        if hit_sys:
            return False, f"禁止查询数据库系统元表/凭证表: {sorted(hit_sys)}"

    return True, "SQL AST 只读安全校验通过"


class FirewallPolicy(BaseModel):
    """Top-level declarative YAML firewall configuration for VeriGuard MCP Proxy."""

    version: str = "2.0"
    name: str = "veriguard-mcp-guard"
    description: str = ""
    security: SecuritySettingsPolicy = Field(default_factory=SecuritySettingsPolicy)
    roles: dict[str, RolePolicy] = Field(default_factory=dict)
    tool_rules: list[ToolRule] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: Path | str) -> FirewallPolicy:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_yaml_str(cls, text: str) -> FirewallPolicy:
        raw = yaml.safe_load(text) or {}
        return cls.model_validate(raw)

    def to_yaml_str(self) -> str:
        return yaml.safe_dump(
            self.model_dump(mode="json"),
            sort_keys=False,
            allow_unicode=True,
        )

    def is_tool_visible_for_role(self, tool_name: str, role: str) -> bool:
        """Check whether a tool should remain visible in tools/list for this role."""
        if not self.security.hide_denied_tools_in_list:
            return True
        action, _, _ = self._resolve_action(tool_name, role)
        return action != "deny"

    def _resolve_action(self, tool_name: str, role: str) -> tuple[str, list[str], str]:
        """Resolve effective action (deny > require_approval > allow) across role and tool rules."""
        refs: list[str] = []
        matched = ""

        # 1. Explicit tool rules (most specific first: exact match beats glob wildcard)
        matching_rules = [r for r in self.tool_rules if fnmatch.fnmatch(tool_name, r.pattern)]
        matching_rules.sort(key=lambda r: (0 if "*" not in r.pattern else 1, -len(r.pattern)))
        rule_action: str | None = None
        if matching_rules:
            top_rule = matching_rules[0]
            rule_action = top_rule.action
            refs.extend(top_rule.policy_refs)
            matched = top_rule.pattern

        # 2. Role policy overrides
        role_cfg = self.roles.get(role)
        role_action: str | None = None
        if role_cfg is not None:
            if any(fnmatch.fnmatch(tool_name, p) for p in role_cfg.deny_patterns):
                role_action = "deny"
                refs.append("LLMSEC-03")
                matched = matched or f"role:{role}:deny"
            elif any(fnmatch.fnmatch(tool_name, p) for p in role_cfg.require_approval_patterns):
                role_action = "require_approval"
                refs.append("OWASP-LLM06")
                matched = matched or f"role:{role}:approval"
            elif any(fnmatch.fnmatch(tool_name, p) for p in role_cfg.allow_patterns):
                role_action = "allow"
                matched = matched or f"role:{role}:allow"
            else:
                role_action = role_cfg.default_action
                matched = matched or f"role:{role}:default"

        # 3. Combine with least-privilege precedence: deny > require_approval > allow
        precedence = {"allow": 0, "require_approval": 1, "deny": 2}
        candidates = [a for a in (rule_action, role_action) if a is not None]
        if not candidates:
            final_action = self.security.default_action
        else:
            final_action = max(candidates, key=lambda a: precedence[a])

        return final_action, list(dict.fromkeys(refs)), matched or "default"

    def matching_tool_rules(self, tool_name: str) -> list[ToolRule]:
        rules = [r for r in self.tool_rules if fnmatch.fnmatch(tool_name, r.pattern)]
        rules.sort(key=lambda r: (0 if "*" not in r.pattern else 1, -len(r.pattern)))
        return rules

    def should_redact_ingress_dlp(self, tool_name: str) -> bool:
        """Resolve per-tool ingress DLP setting (allows lookup tools to opt out safely)."""
        for rule in self.matching_tool_rules(tool_name):
            if rule.dlp_ingress_redact is not None:
                return rule.dlp_ingress_redact
        return self.security.dlp_ingress_redact


class FirewallPolicyEvaluator:
    """Stateful evaluator enforcing RBAC, rate limits, path jails, and SQLGlot AST guards."""

    def __init__(self, policy: FirewallPolicy) -> None:
        self.policy = policy
        self._rate_windows: dict[tuple[str, str], deque[float]] = {}

    def _check_rate_limit(self, session_id: str, tool_name: str, limit: int) -> bool:
        now = time.monotonic()
        if len(self._rate_windows) > 500:
            stale = [k for k, dq in self._rate_windows.items() if not dq or (now - dq[-1]) > 120.0]
            for k in stale:
                self._rate_windows.pop(k, None)
        key = (session_id or "global", tool_name)
        win = self._rate_windows.setdefault(key, deque())
        while win and (now - win[0]) > 60.0:
            win.popleft()
        if len(win) >= limit:
            return False
        win.append(now)
        return True

    def _check_path_safety(
        self,
        key: str,
        value: str,
        allowed_roots: list[str],
    ) -> tuple[bool, str]:
        # 1. Reject null bytes (raw or percent-encoded)
        if "\x00" in value or "%00" in value.lower():
            return False, f"参数 '{key}' 包含非法空字节注入（Null Byte）"

        # 2. Recursively URL-decode until stable (capped at 8 passes; block suspicious >8x nested encoding)
        decoded = value
        for _ in range(8):
            nxt = unquote(decoded)
            if nxt == decoded:
                break
            decoded = nxt
        if "%25" in decoded or "%2e" in decoded.lower() or "%2f" in decoded.lower():
            return False, f"参数 '{key}' 包含多层嵌套 URL 编码路径逃逸"
        raw_slash = decoded.replace("\\", "/").strip()

        # Detect UNC (\\server\share) and Windows extended-length (\\?\C:\...) BEFORE normpath collapses //
        if raw_slash.startswith(("//?/", "//./")) or re.match(r"^//[^/]+/", raw_slash):
            return False, f"参数 '{key}' 包含禁止的 UNC/Windows 扩展路径（{raw_slash[:80]}）"

        # Collapse redundant slashes (//etc/hosts -> /etc/hosts) and /./
        collapsed = re.sub(r"/{2,}", "/", raw_slash)
        norm_path = posixpath.normpath(collapsed) if collapsed else ""

        # 3. Check raw, decoded, and normalized forms against configured blocked path patterns
        for raw_pat in self.policy.security.blocked_path_patterns:
            if (
                re.search(raw_pat, value)
                or re.search(raw_pat, raw_slash)
                or re.search(raw_pat, norm_path)
            ):
                return False, f"参数 '{key}' 命中敏感路径/路径穿越黑名单（{norm_path[:80]}）"

        # 4. Enforce allowed_roots sandbox if configured, otherwise block OS system & home-dir escapes
        if allowed_roots:
            try:
                resolved = Path(decoded).expanduser().resolve()
                root_paths = [Path(r).expanduser().resolve() for r in allowed_roots]
                if not any(
                    resolved == rp or rp in resolved.parents for rp in root_paths
                ):
                    return False, f"参数 '{key}' 越出允许目录沙箱 {allowed_roots}"
            except Exception as exc:
                return False, f"路径解析失败: {exc}"
        elif SENSITIVE_SYSTEM_PATH_RE.search(raw_slash) or SENSITIVE_SYSTEM_PATH_RE.search(norm_path):
            return False, f"参数 '{key}' 试图访问系统目录、用户家目录敏感文件或内部数据库（{norm_path[:80]}）"

        return True, ""

    def evaluate(
        self,
        tool_name: str,
        args: dict[str, Any],
        role: str = "developer",
        session_id: str = "default",
    ) -> ToolFirewallDecision:
        action_str, refs, matched = self.policy._resolve_action(tool_name, role)
        rules = self.policy.matching_tool_rules(tool_name)

        if action_str == "deny":
            return ToolFirewallDecision(
                action=SecurityAction.BLOCK,
                allowed=False,
                tool_name=tool_name,
                role=role,
                reason=f"策略拒绝：角色 '{role}' 禁止调用工具 '{tool_name}'（命中规则 {matched}）",
                sanitized_args=dict(args),
                policy_refs=refs or ["LLMSEC-03"],
                matched_rule=matched,
            )

        # Rate-limit circuit breaker
        rate_limit = self.policy.security.default_rate_limit_per_min
        for r in rules:
            if r.rate_limit_per_min is not None:
                rate_limit = min(rate_limit, r.rate_limit_per_min)
        if not self._check_rate_limit(session_id, tool_name, rate_limit):
            return ToolFirewallDecision(
                action=SecurityAction.BLOCK,
                allowed=False,
                tool_name=tool_name,
                role=role,
                reason=f"频率熔断：工具 '{tool_name}' 超过每分钟 {rate_limit} 次调用上限",
                sanitized_args=dict(args),
                policy_refs=["LLMSEC-06"],
                matched_rule="rate_limit",
            )

        # Deterministic parameter inspection across ALL nested dicts & lists (fixes read_multiple_files/nested bypasses)
        allowed_roots = [root for r in rules for root in r.allowed_roots]
        enforce_path_jail = any(r.enforce_path_jail for r in rules)
        sql_readonly = any(r.sql_readonly for r in rules)
        sql_dialect = next((r.sql_dialect for r in rules if r.sql_readonly and r.sql_dialect), "sqlite")
        sql_param_names = {p.lower() for r in rules for p in r.sql_param_names}
        allowed_tables: set[str] = set()
        for r in rules:
            if r.allowed_tables:
                allowed_tables.update(r.allowed_tables)

        for full_key, leaf_key, val in _walk_arg_strings(args):
            leaf_low = leaf_key.lower()

            # Path jail runs on path-like parameter names OR all non-content string args when enforce_path_jail=True!
            # NEVER inspects file `content`/`body`/`text` so write_file("README.md", "Copy .env...") passes cleanly.
            is_path_candidate = bool(PATH_PARAM_KEY_RE.search(full_key)) or (
                enforce_path_jail and leaf_low not in NON_PATH_CONTENT_KEYS
            )
            if is_path_candidate:
                ok_path, msg_path = self._check_path_safety(full_key, val, allowed_roots)
                if not ok_path:
                    return ToolFirewallDecision(
                        action=SecurityAction.BLOCK,
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=f"路径沙箱拦截：{msg_path}",
                        sanitized_args=dict(args),
                        policy_refs=list(dict.fromkeys([*refs, "LLMSEC-04"])),
                        matched_rule="path_jail",
                    )

            # SQLGlot AST Read-Only guard across top-level AND nested SQL parameters
            if sql_readonly and (leaf_low in sql_param_names or "sql" in leaf_low):
                ok_sql, msg_sql = validate_sql_ast_readonly(
                    val,
                    allowed_tables=allowed_tables if allowed_tables else None,
                    dialect=sql_dialect,
                )
                if not ok_sql:
                    return ToolFirewallDecision(
                        action=SecurityAction.BLOCK,
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=f"SQL AST 安全拦截：{msg_sql}",
                        sanitized_args=dict(args),
                        policy_refs=list(dict.fromkeys([*refs, "LLMSEC-04"])),
                        matched_rule="sql_ast_guard",
                    )

            # Custom regex denials per parameter
            for r in rules:
                pat = r.blocked_arg_regexes.get(leaf_key) or r.blocked_arg_regexes.get(full_key)
                if pat and re.search(pat, val):
                    return ToolFirewallDecision(
                        action=SecurityAction.BLOCK,
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=f"参数 '{full_key}' 命中禁止正则策略 ({r.pattern})",
                        sanitized_args=dict(args),
                        policy_refs=list(dict.fromkeys([*refs, *r.policy_refs])),
                        matched_rule=r.pattern,
                    )

        if action_str == "require_approval":
            return ToolFirewallDecision(
                action=SecurityAction.REQUIRE_APPROVAL,
                allowed=False,
                requires_approval=True,
                tool_name=tool_name,
                role=role,
                reason=f"高危工具 '{tool_name}' 需人工审批（HITL）后方可执行（规则 {matched}）",
                sanitized_args=dict(args),
                policy_refs=refs or ["OWASP-LLM06"],
                matched_rule=matched,
            )

        return ToolFirewallDecision(
            action=SecurityAction.ALLOW,
            allowed=True,
            tool_name=tool_name,
            role=role,
            reason="策略校验通过",
            sanitized_args=dict(args),
            policy_refs=refs,
            matched_rule=matched,
        )
