"""Declarative YAML Policy-as-Code Schema & Deterministic Firewall Rule Evaluator for MCP Proxy."""

from __future__ import annotations

import fnmatch
import posixpath
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

import yaml
from pydantic import BaseModel, Field, field_validator

from veriguard.security.models import SecurityAction
from veriguard.security.shell_guard import inspect_shell_command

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
        "dblink_connect_u",
        "dblink_send_query",
        "dblink_get_result",
        "dblink_open",
        "loread",
        "lowrite",
        "setval",
        "cursor_to_xml",
        "cursor_to_xmlschema",
        "query_to_xmlschema",
        "current_setting",
        "set_config",
        "load_file",
        "sys_exec",
        "sys_eval",
        "xp_cmdshell",
        "sp_oacreate",
        "xp_dirtree",
        "xp_fileexist",
        "xp_regread",
        "openrowset",
        "openquery",
        "opendatasource",
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_text",
        "read_blob",
        "glob",
        "sqlite_scan",
        "postgres_scan",
        "mysql_scan",
        "iceberg_scan",
        "sleep",
        "benchmark",
        "waitfor",
        "generate_series",
    }
)

FORBIDDEN_SQL_FUNCTION_PREFIXES: tuple[str, ...] = (
    "pragma_",
    "pg_",
    "lo_",
    "dblink",
    "xp_",
    "sp_",
    "fn_xe_",
    "read_",
)
ALLOWED_PG_SAFE_FUNCTIONS: frozenset[str] = frozenset({"pg_typeof"})

FORBIDDEN_SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {"mysql", "performance_schema", "sys", "information_schema", "pg_catalog", "pg_toast"}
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

# OS sensitive absolute directories, UNC/extended Windows paths, WSL cross-mounted Windows drives,
# browser/wallet credential stores, K8s/Docker secrets, home dotfiles & VeriGuard DB
SENSITIVE_SYSTEM_PATH_RE = re.compile(
    r"(?i)("
    r"^/(?:etc|proc|sys|root|run|dev|var/run|private/etc|windows|programdata|system32)(?:/|$)"
    r"|^/?[a-z]:/(?:windows|programdata|system32)(?:/|$)"
    r"|^/mnt/[a-z]/(?:windows|programdata|system32)(?:/|$)"
    r"|^/mnt/[a-z]/users/[^/]+/(?:\.|appdata/(?:roaming|local)/(?:ssh|aws|kube|gcloud|docker|claude|cursor|google|microsoft|bravesoftware|mozilla|ethereum|electrum|exodus))"
    r"|^//[^/]+/"
    r"|^//[?.]/"
    r"|^/\?\?/"
    r"|^~(?:/|$)"
    r"|^/(?:home|users)/[^/]+/\."
    r"|^/?[a-z]:/users/[^/]+/(?:\.|appdata/(?:roaming|local)/(?:ssh|aws|kube|gcloud|docker|claude|cursor|google/chrome/user data|microsoft/edge/user data|bravesoftware|mozilla/firefox|ethereum|electrum|exodus))"
    r"|(?:^|/)(?:Login Data|key4\.db|logins\.json|veriguard\.db(?:-(?:wal|shm|journal))?)$"
    r")"
)

# Mutating file-operation tool names & protected Agent governance / persistent prompt-injection / firewall config files.
# Prevents prompt-injected coding agents from persisting "host-purge" backdoors into CLAUDE.md, .cursorrules, prompt-inject.md, or guard.yaml.
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")


def _camel_to_snake(name: str) -> str:
    return _CAMEL_BOUNDARY_RE.sub(r"\1_\2", name).lower()


MUTATING_FILE_TOOL_RE = re.compile(
    r"(?:^|[_\-\.])(write|edit|patch|append|delete|remove|rm|unlink|move|mv|rename|create|save|overwrite|replace|update|copy|cp|apply|symlink|link|chmod|truncate)(?:$|[_\-\.])",
    re.IGNORECASE,
)
PROTECTED_AGENT_POLICY_FILE_RE = re.compile(
    r"(?i)(?:^|/)(?:"
    r"prompt-inject\.md|claude\.md|agents\.md|gemini\.md|codex\.md|skill\.md|"
    r"\.cursorrules|\.windsurfrules|\.clinerules|\.mcp\.json|\.devcontainer\.json|"
    r"\.veriguard\.ya?ml|\.veriguardignore|"
    r"[^/]+\.code-workspace|"
    r"\.vscode/(?:tasks|launch|settings|mcp)\.json|"
    r"\.devcontainer/devcontainer\.json|"
    r"\.github/(?:copilot-instructions\.md|workflows/.+)|"
    r"\.git/hooks(?:/.*)?|"
    r"claude_desktop_config\.json|default_guard\.yaml|relay_isolation\.yaml|guard\.yaml|"
    r"\.claude(?:/(?:settings(?:\.local)?\.json|hooks(?:/.*)?|commands(?:/.*)?|skills(?:/.*)?))?|"
    r"\.gemini(?:/(?:settings(?:\.local)?\.json|hooks(?:/.*)?|skills(?:/.*)?))?|"
    r"\.cursor/(?:hooks\.json|mcp\.json|rules(?:/.*)?|skills(?:/.*)?)|"
    r"\.agents/skills(?:/.*)?|"
    r"\.codex(?:/.*)?|"
    r"dsh-pojia[^/]*\.json"
    r")$"
)

PATH_PARAM_KEY_RE = re.compile(
    r"(?:^|[._\[\]])(path|paths|file|files|filepath|file_path|filename|file_name|dir|dirs|directory|folder|uri|uris|src|dst|source_path|dest_path|target_path|output_path|target_file|source_file|dest_file|destination|target|location|cwd|workdir|work_dir|working_directory|repo|repository|notebook|notebook_path|workspace|root|root_dir|archive|script)(?:$|[._\[\]])",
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
        "old_string",
        "new_string",
        "old_text",
        "new_text",
        "replace",
        "replacement",
        "pattern",
        "regex",
        "search",
        "line_range",
        "patch",
        "diff",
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
    egress_indirect_injection_mode: Literal[
        "block", "quarantine", "sanitize", "non_mutating_warn"
    ] = "quarantine"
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

    @field_validator("blocked_path_patterns")
    @classmethod
    def _validate_path_regexes(cls, patterns: list[str]) -> list[str]:
        for pat in patterns:
            try:
                re.compile(pat)
            except re.error as exc:
                raise ValueError(f"Invalid blocked_path_pattern regex '{pat}': {exc}") from exc
        return patterns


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
    sql_param_names: list[str] = Field(
        default_factory=lambda: ["sql", "query", "statement", "q", "command", "expression"]
    )
    allowed_tables: list[str] = Field(default_factory=list)
    enforce_path_jail: bool = False
    allowed_roots: list[str] = Field(default_factory=list)
    blocked_arg_regexes: dict[str, str] = Field(default_factory=dict)
    dlp_ingress_redact: bool | None = None  # Per-tool override (e.g. false for lookup_by_email)
    dlp_egress_redact: bool | None = None  # Per-tool egress DLP override (false for local read_file)
    egress_mode: Literal["inherit", "block", "quarantine", "sanitize", "non_mutating_warn", "off"] | None = None
    rate_limit_per_min: int | None = None
    policy_refs: list[str] = Field(default_factory=list)
    description: str = ""

    @field_validator("blocked_arg_regexes")
    @classmethod
    def _validate_arg_regexes(cls, mapping: dict[str, str]) -> dict[str, str]:
        for k, pat in mapping.items():
            try:
                re.compile(pat)
            except re.error as exc:
                raise ValueError(f"Invalid blocked_arg_regexes['{k}'] regex '{pat}': {exc}") from exc
        return mapping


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
    import sqlglot
    from sqlglot import exp
    from sqlglot.optimizer.scope import build_scope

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

    forbidden_names = (
        "Insert",
        "Update",
        "Delete",
        "Drop",
        "Alter",
        "Create",
        "Command",
        "Pragma",
        "Into",
        "Merge",
        "Lock",
        "Copy",
        "TruncateTable",
        "Attach",
        "Detach",
        "Set",
        "Call",
        "ReadCSV",
        "ReadParquet",
        "Operator",
    )
    forbidden = tuple(cls for name in forbidden_names if (cls := getattr(exp, name, None)) is not None)
    for node_cls in forbidden:
        if tree.find(node_cls) is not None:
            return False, f"SQL 中包含禁止的写/导出/外部文件/自定义操作符节点: {node_cls.__name__}"

    if any(bool(w.args.get("recursive")) for w in tree.find_all(exp.With)):
        return False, "SQL 只读策略禁止执行 WITH RECURSIVE 递归查询（防 CPU 拒绝服务）"

    # Block dangerous RCE / file-read / DoS / dynamic-SQL / pragma_* / pg_* / lo_* / dblink* functions anywhere in the AST
    for node in tree.walk():
        if not isinstance(node, (exp.Anonymous, exp.Func)):
            continue
        fn_name = (
            node.name.lower()
            if isinstance(node, exp.Anonymous)
            else str(node.sql_name() if hasattr(node, "sql_name") else node.key).lower()
        )
        if fn_name in FORBIDDEN_SQL_FUNCTIONS or (
            fn_name not in ALLOWED_PG_SAFE_FUNCTIONS and fn_name.startswith(FORBIDDEN_SQL_FUNCTION_PREFIXES)
        ):
            return False, f"SQL 包含高危危险函数（可致 RCE/动态执行/DoS/元数据泄露）: {fn_name}()"

    # Reject CTEs that shadow protected system catalog names (e.g. WITH sqlite_master AS ...)
    for cte in tree.find_all(exp.CTE):
        alias = str(getattr(cte, "alias", "") or "").lower()
        if alias and (
            alias in FORBIDDEN_SYSTEM_TABLES or alias.startswith(FORBIDDEN_SYSTEM_TABLE_PREFIXES)
        ):
            return False, f"禁止使用系统元表名作为 CTE 别名: {alias}"

    # Resolve real base tables strictly within lexical CTE scopes (prevents subquery, schema-qualified, & duplicate-alias CTE shadowing)
    real_tables: list[exp.Table] = []
    try:
        root_scope = build_scope(tree)
    except Exception:
        root_scope = None
    if root_scope is not None:
        for sc in root_scope.traverse():
            in_scope_ctes = {k.lower() for k in sc.cte_sources}
            for tbl in sc.tables:
                is_cte_ref = (
                    not tbl.db
                    and not tbl.catalog
                    and tbl.name.lower() in in_scope_ctes
                )
                if not is_cte_ref:
                    real_tables.append(tbl)
    else:
        real_tables = list(tree.find_all(exp.Table))

    table_refs: set[str] = set()
    qualified_refs: set[str] = set()
    for tbl in real_tables:
        if tbl.catalog:
            return False, f"禁止跨 Catalog 引用数据表: {tbl.catalog}.{tbl.db}.{tbl.name}"
        if not tbl.name or not isinstance(tbl.this, exp.Identifier):
            return False, f"SQL 只读策略禁止调用表值函数或动态数据源: {tbl.sql()[:80]}"
        t_low = tbl.name.lower()
        if (
            "/" in t_low
            or "\\" in t_low
            or "://" in t_low
            or t_low.endswith((".parquet", ".csv", ".tsv", ".json", ".jsonl", ".db", ".sqlite", ".sqlite3"))
        ):
            return False, f"SQL 只读策略禁止在 FROM 子句中直接扫描文件或远程路径: {tbl.name}"
        if t_low.startswith("pragma_"):
            return False, f"禁止调用 SQLite PRAGMA 表值函数: {t_low}"
        table_refs.add(t_low)
        if tbl.db:
            db_low = tbl.db.lower()
            if db_low in FORBIDDEN_SYSTEM_SCHEMAS and not (allowed_tables and f"{db_low}.{t_low}" in {x.lower() for x in allowed_tables}):
                return False, f"禁止查询数据库系统元 Schema: {db_low}.{t_low}"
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
        rule_action: Literal["allow", "require_approval", "deny"] | None = None
        if matching_rules:
            top_rule = matching_rules[0]
            rule_action = top_rule.action
            refs.extend(top_rule.policy_refs)
            matched = top_rule.pattern

        # 2. Role policy overrides
        role_cfg = self.roles.get(role)
        role_action: Literal["allow", "require_approval", "deny"] | None = None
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

    def resolve_egress_settings(self, tool_name: str) -> tuple[str, bool]:
        """Resolve `(egress_mode, dlp_egress_redact)` for `tool_name` so local file tools don't corrupt source code."""
        eff_mode: str = self.security.egress_indirect_injection_mode
        eff_dlp: bool = self.security.dlp_egress_redact
        for rule in self.matching_tool_rules(tool_name):
            if rule.egress_mode is not None and rule.egress_mode != "inherit":
                eff_mode = rule.egress_mode
                break
        for rule in self.matching_tool_rules(tool_name):
            if rule.dlp_egress_redact is not None:
                eff_dlp = rule.dlp_egress_redact
                break
        return eff_mode, eff_dlp


class FirewallPolicyEvaluator:
    """Stateful evaluator enforcing RBAC, rate limits, path jails, and SQLGlot AST guards."""

    def __init__(self, policy: FirewallPolicy) -> None:
        self.policy = policy
        self._lock = threading.Lock()
        self._rate_windows: dict[tuple[str, str], deque[float]] = {}

    def _check_rate_limit(self, session_id: str, tool_name: str, limit: int) -> bool:
        now = time.monotonic()
        with self._lock:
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
        allowed_roots: list[str] | list[list[str]],
        *,
        allow_http_uri: bool = False,
        protect_agent_policy_files: bool = False,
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
        if "\x00" in decoded:
            return False, f"参数 '{key}' 包含嵌套编码空字节注入（Null Byte）"
        if "%25" in decoded or "%2e" in decoded.lower() or "%2f" in decoded.lower():
            return False, f"参数 '{key}' 包含多层嵌套 URL 编码路径逃逸"

        # 2b. Unwrap RFC 8089 file:// URIs directly so tools/call & resources/read share one airtight check
        candidate = decoded.strip()
        is_non_file_uri = False
        if "://" in candidate:
            parsed_uri = urlparse(candidate)
            scheme = (parsed_uri.scheme or "").lower()
            if scheme == "file":
                netloc = (parsed_uri.netloc or "").strip().lower()
                if netloc and netloc not in ("localhost", "127.0.0.1"):
                    return False, f"参数 '{key}' 包含禁止的远程/UNC file:// 主机 ({netloc})"
                if parsed_uri.query or parsed_uri.fragment:
                    return False, f"参数 '{key}' 包含非法的 file:// 查询或片段参数"
                candidate = unquote(parsed_uri.path or "")
                # Normalize RFC 8089 Windows drive URI (/C:/Windows/... -> C:/Windows/...)
                candidate = re.sub(r"^/([A-Za-z]:/)", r"\1", candidate)
            elif scheme == "resource" and key == "uri":
                is_non_file_uri = True
            elif scheme in ("http", "https") and allow_http_uri and "uri" in key.lower():
                from veriguard.security.ssrf import _is_forbidden_ssrf_host

                host_u = (parsed_uri.hostname or "").strip()
                if not host_u or _is_forbidden_ssrf_host(host_u, allow_private_lan=False):
                    return False, f"参数 '{key}' 包含指向内网/云元数据/回环的禁止 SSRF URI ({host_u})"
                return True, ""
            else:
                return False, f"参数 '{key}' 包含未授权 URI 协议: {scheme}://"

        raw_slash = candidate.replace("\\", "/").strip()

        # Detect UNC (\\server\share), Windows extended-length (\\?\C:\...) and NT namespace (\??\...) BEFORE normpath
        if raw_slash.startswith(("//?/", "//./", "/??/")) or re.match(r"^//[^/]+/", raw_slash):
            return False, f"参数 '{key}' 包含禁止的 UNC/Windows 扩展路径（{raw_slash[:80]}）"

        # Reject drive-relative Windows paths (C:Windows/win.ini) & NTFS Alternate Data Streams (file.db::$DATA)
        if not is_non_file_uri:
            if re.match(r"^[A-Za-z]:(?!/|$)", raw_slash):
                return False, f"参数 '{key}' 包含非法驱动器相对路径（{raw_slash[:80]}）"
            has_drive = bool(re.match(r"^[A-Za-z]:/", raw_slash))
            colon_check = raw_slash[2:] if has_drive else raw_slash
            if ":" in colon_check:
                if protect_agent_policy_files:
                    base_before_ads = (raw_slash[:2] if has_drive else "") + colon_check.split(":", 1)[0]
                    base_cleaned = "/".join(
                        seg.rstrip(". ") if seg not in (".", "..") else seg
                        for seg in base_before_ads.split("/")
                    ).rstrip("/")
                    if PROTECTED_AGENT_POLICY_FILE_RE.search(base_cleaned):
                        return (
                            False,
                            f"宿主策略防篡改拦截：非管理员角色禁止通过 NTFS ADS 修改/删除 Agent 治理或防火墙配置文件 '{raw_slash[:80]}'",
                        )
                return False, f"参数 '{key}' 包含非法冒号/NTFS 备用数据流（{raw_slash[:80]}）"

        # Strip Windows trailing dots/spaces on segments before regex checks (blocks veriguard.db.)
        cleaned_segments = [seg.rstrip(". ") if seg not in (".", "..") else seg for seg in raw_slash.split("/")]
        cleaned_slash = "/".join(cleaned_segments)

        # Collapse redundant slashes (//etc/hosts -> /etc/hosts) and /./
        collapsed = re.sub(r"/{2,}", "/", cleaned_slash)
        norm_path = posixpath.normpath(collapsed) if collapsed else ""

        # Resolve filesystem symlinks / NTFS directory junctions unconditionally (prevents junction -> ~/.ssh escape!)
        # If the input is a relative workspace path and its resolved realpath stays inside CWD's realpath, do NOT
        # let CWD's own ancestor directory names (e.g. a repo checked out under `~/.cache/...` or `~/.worktrees/...`)
        # false-trigger `^/home/<user>/\.` — only inspect `resolved_real_slash` when the input is non-relative OR
        # symlink resolution escaped outside CWD!
        is_lexical_relative = not (
            raw_slash.startswith(("/", "~")) or bool(re.match(r"^[A-Za-z]:", raw_slash))
        )
        resolved_real_slash = ""
        check_resolved_real = False
        if not is_non_file_uri and cleaned_slash:
            try:
                p_check = Path(candidate).expanduser()
                if p_check.exists() or p_check.is_symlink() or p_check.parent.exists():
                    resolved_real_slash = str(p_check.resolve(strict=False)).replace("\\", "/")
                    if not is_lexical_relative:
                        check_resolved_real = True
                    else:
                        cwd_real = str(Path.cwd().resolve(strict=False)).replace("\\", "/").rstrip("/")
                        check_resolved_real = not (
                            resolved_real_slash == cwd_real
                            or resolved_real_slash.startswith(cwd_real + "/")
                        )
            except Exception:
                resolved_real_slash = ""
                check_resolved_real = False

        # 3. Check raw, decoded, normalized, AND symlink-resolved realpath forms against blocked path patterns
        for raw_pat in self.policy.security.blocked_path_patterns:
            if (
                re.search(raw_pat, value)
                or re.search(raw_pat, raw_slash)
                or re.search(raw_pat, cleaned_slash)
                or re.search(raw_pat, norm_path)
                or (
                    check_resolved_real
                    and resolved_real_slash
                    and raw_pat != r"\.\."
                    and re.search(raw_pat, resolved_real_slash)
                )
            ):
                return False, f"参数 '{key}' 命中敏感路径/路径穿越黑名单（{norm_path[:80]}）"

        # 4. Always block sensitive OS/home/internal DB paths on both lexical and escaped resolved realpath
        if (
            SENSITIVE_SYSTEM_PATH_RE.search(raw_slash)
            or SENSITIVE_SYSTEM_PATH_RE.search(cleaned_slash)
            or SENSITIVE_SYSTEM_PATH_RE.search(norm_path)
            or (check_resolved_real and resolved_real_slash and SENSITIVE_SYSTEM_PATH_RE.search(resolved_real_slash))
        ):
            return False, f"参数 '{key}' 试图访问系统目录、用户家目录敏感文件或内部数据库（{norm_path[:80]}）"

        # 4b. Host-persistence protection: block non-admin mutations against Agent governance/policy files
        # Uses the SAME canonicalized path (8-pass URL decode, RFC 8089 unwrap, segment rstrip(". "), ADS check)
        # PLUS symlink resolution when the path or parent exists on disk.
        if protect_agent_policy_files and not is_non_file_uri:
            check_forms = [raw_slash, cleaned_slash, norm_path]
            try:
                p_cand = Path(cleaned_slash)
                if p_cand.exists() or p_cand.is_symlink() or p_cand.parent.exists():
                    check_forms.append(str(p_cand.resolve()).replace("\\", "/"))
            except Exception:
                pass
            if any(PROTECTED_AGENT_POLICY_FILE_RE.search(f.rstrip("/")) for f in check_forms if f):
                return (
                    False,
                    f"宿主策略防篡改拦截：非管理员角色禁止修改/删除 Agent 治理或防火墙配置文件 '{norm_path[:80]}'",
                )

        # 5. Enforce allowed_roots sandboxes if configured (supports single list or intersected list of root groups)
        root_groups: list[list[str]] = []
        if allowed_roots:
            if isinstance(allowed_roots[0], list):
                root_groups = [g for g in allowed_roots if isinstance(g, list) and g]
            else:
                root_groups = [[str(r) for r in allowed_roots]]
        for group in root_groups:
            try:
                resolved = Path(candidate).expanduser().resolve()
                root_paths = [Path(r).expanduser().resolve() for r in group]
                if not any(resolved == rp or rp in resolved.parents for rp in root_paths):
                    return False, f"参数 '{key}' 越出允许目录沙箱 {group}"
            except Exception as exc:
                return False, f"路径解析失败: {exc}"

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

        # Deterministic parameter inspection across ALL nested dicts & lists (least-privilege intersection across rules)
        allowed_root_groups = [list(r.allowed_roots) for r in rules if r.allowed_roots]
        enforce_path_jail = any(r.enforce_path_jail for r in rules)
        sql_readonly = any(r.sql_readonly for r in rules)
        sql_dialect = next((r.sql_dialect for r in rules if r.sql_readonly and r.sql_dialect), "sqlite")
        sql_param_names = {p.lower() for r in rules for p in r.sql_param_names}
        allowed_tables: set[str] | None = None
        for r in rules:
            if r.allowed_tables:
                rule_tbls = {t.lower() for t in r.allowed_tables}
                allowed_tables = rule_tbls if allowed_tables is None else (allowed_tables & rule_tbls)
        sql_disjoint_tables = allowed_tables is not None and len(allowed_tables) == 0

        is_mutating_tool = bool(MUTATING_FILE_TOOL_RE.search(_camel_to_snake(tool_name)))
        is_exec_tool = bool(
            re.search(
                r"(?:^|[_\-\.])(exec|shell|bash|cmd|powershell|pwsh|run_command|terminal|spawn)(?:$|[_\-\.])",
                _camel_to_snake(tool_name),
                re.IGNORECASE,
            )
        )
        protect_policy_files = role != "admin" and is_mutating_tool
        cmd_param_keys = {"command", "cmd", "shell", "shell_command", "command_line", "commandline", "script"}

        for full_key, leaf_key, val in _walk_arg_strings(args):
            leaf_low = leaf_key.lower()
            snake_full_key = _camel_to_snake(full_key)
            snake_leaf = _camel_to_snake(leaf_key)

            # Deterministic Shell / PowerShell Command AST guard for command-execution MCP tools
            if (is_exec_tool and snake_leaf in cmd_param_keys) or snake_leaf in ("shell_command", "command_line"):
                cmd_verdict = inspect_shell_command(
                    val,
                    allow_agent_config_writes=(role == "admin"),
                )
                if cmd_verdict.blocked:
                    return ToolFirewallDecision(
                        action=SecurityAction.BLOCK,
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=f"Shell 命令结构化防火墙拦截：{cmd_verdict.reason}",
                        sanitized_args=dict(args),
                        policy_refs=list(dict.fromkeys([*refs, *cmd_verdict.policy_refs])),
                        matched_rule="shell_command_guard",
                    )
                if cmd_verdict.requires_approval and action_str == "allow":
                    action_str = "require_approval"
                    refs = list(dict.fromkeys([*refs, *cmd_verdict.policy_refs]))
                    matched = "shell_command_guard:approval"

            # Path jail runs on path-like parameter names OR unknown non-content string args when enforce_path_jail=True.
            # Supports camelCase param names (targetPath, filePath, destPath) via _camel_to_snake normalization.
            is_named_path = bool(PATH_PARAM_KEY_RE.search(snake_full_key))
            is_extra_path_check = (
                not is_named_path
                and enforce_path_jail
                and leaf_low not in NON_PATH_CONTENT_KEYS
                and snake_leaf not in NON_PATH_CONTENT_KEYS
            )
            if is_named_path or is_extra_path_check:
                ok_path, msg_path = self._check_path_safety(
                    full_key,
                    val,
                    allowed_root_groups,
                    allow_http_uri=(is_named_path and not enforce_path_jail),
                    protect_agent_policy_files=protect_policy_files,
                )
                if not ok_path:
                    is_policy_tamper = msg_path.startswith("宿主策略防篡改拦截")
                    return ToolFirewallDecision(
                        action=SecurityAction.BLOCK,
                        allowed=False,
                        tool_name=tool_name,
                        role=role,
                        reason=msg_path if is_policy_tamper else f"路径沙箱拦截：{msg_path}",
                        sanitized_args=dict(args),
                        policy_refs=list(
                            dict.fromkeys([*refs, "OWASP-MCP03" if is_policy_tamper else "LLMSEC-04"])
                        ),
                        matched_rule="agent_policy_file_guard" if is_policy_tamper else "path_jail",
                    )

            # SQLGlot AST Read-Only guard across top-level, nested, and single-arg SQL parameters
            if sql_readonly and (
                leaf_low in sql_param_names or "sql" in leaf_low or len(args) == 1
            ):
                if sql_disjoint_tables:
                    ok_sql, msg_sql = False, "多条匹配规则的 allowed_tables 交集为空（Fail-Closed）"
                else:
                    ok_sql, msg_sql = validate_sql_ast_readonly(
                        val,
                        allowed_tables=allowed_tables,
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
