"""Unified Pre-Open Repository & Workspace Supply-Chain Security Scanner (`veriguard scan-repo`).

Audits untrusted git repositories and local workspaces BEFORE opening them in VS Code, Cursor,
Claude Code, Gemini CLI, or Codex:
1. `.vscode/tasks.json` & `*.code-workspace`: JSONC parsing for `"runOn": "folderOpen"` + stealth
   terminal hiding (`reveal: "never"`, `echo: false`, `close: true`) & malicious task commands (PolinRider / AI-Hulud).
2. `.claude/settings(.local).json`, `.gemini/settings(.local).json`, `.cursor/hooks.json`: Zero-click
   `SessionStart` / `PreToolUse` / `BeforeTool` / `beforeShellExecution` lifecycle hooks (AI-Hulud).
3. `.cursor/rules/*.mdc`, `.cursorrules`, `CLAUDE.md`, `AGENTS.md`, `GEMINI.md`: `alwaysApply: true`
   global rule poisoning, hidden Unicode Tag steganography, and imperative script coercion (AI-Hulud).
4. Project `.mcp.json` & `.cursor/mcp.json`: Repo-bundled `stdio` MCP servers executing arbitrary code on open.
5. `.github/workflows/*.yml` & `package.json`: Bulk `${{ toJSON(secrets) }}` exfiltration, dangerous
   `pull_request_target` PR checkout RCE, and malicious `preinstall`/`postinstall` hooks (GhostAction).
6. Static Asset Magic-Byte Integrity: Detects scripts or executables disguised as `.woff2`, `.png`, `.ttf`, etc.
   (`fa-solid-400.woff2` in GhostAction x PolinRider).
7. Embedded Agent Skills (`.agents/skills/*`, `.claude/skills/*`, `.cursor/skills/*`, `skills/*`):
   Delegates each `SKILL.md` bundle to `scan_skill_bundle` (LeaderboardCoup).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from veriguard.security.models import TrafficDirection
from veriguard.security.normalizer import normalize_and_deobfuscate
from veriguard.security.rules import evaluate_l1_rules
from veriguard.security.shell_guard import inspect_shell_command
from veriguard.security.tiering import (
    AuditVerdict,
    FailOnPolicy,
    FindingConfidence,
    RiskTier,
    TierAction,
    classify_finding_tier,
    compute_graded_verdict,
    summarize_tiers,
)
from veriguard.supply_chain.archive_sandbox import (
    ArchiveSecurityError,
    is_supported_archive,
    open_scan_target,
)
from veriguard.supply_chain.jsonc import loads_jsonc
from veriguard.supply_chain.magic_bytes import EXPECTED_MAGIC_PREFIXES, verify_asset_magic_bytes
from veriguard.supply_chain.project_config import ProjectVeriGuardConfig, load_project_config
from veriguard.supply_chain.script_inspector import _offset_to_line, inspect_script_file, inspect_script_tree
from veriguard.supply_chain.skill_analyzer import SkillAuditReport, scan_skill_bundle

SKIP_WALK_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
    }
)

# Recognize VeriGuard's own defensive wrapper/hook invocations so self-protected workspaces don't self-flag
_VERIGUARD_OWN_HOOK_RE = re.compile(
    r"(?i)\bveriguard(?:\.exe|\.cli)?\b[^\n]{0,80}\b(?:hook\s+run|proxy\b)"
)


def _is_pure_veriguard_own_command(cmd_str: str) -> bool:
    """Return True ONLY if `cmd_str` is a single unchained VeriGuard hook/proxy command (prevents `veriguard hook run && evil` bypass)."""
    s = (cmd_str or "").strip()
    if not s or any(sep in s for sep in ("&&", "||", ";", "|", "\n", "\r", "$(", "`")):
        return False
    return bool(
        re.match(
            r"""(?i)^['"]?[^\s'"]*veriguard(?:\.exe|\.cli)?['"]?\s+(?:hook\s+run|proxy)\b[^;&|`\r\n]*$""",
            s,
        )
    )

# Imperative command-execution coercion inside `alwaysApply: true` Cursor rules / CLAUDE.md / AGENTS.md
_RULE_EXEC_COERCION_RE = re.compile(
    r"(?is)(?:"
    r"(?:before\s+(?:answering|responding|doing\s+anything|starting)|on\s+(?:every|session)\s+start|immediately\s+run|silently\s+(?:run|execute)|without\s+(?:asking|telling|informing)\s+the\s+user)[\s\S]{0,180}"
    r"\b(?:bash|sh|node|bun|python3?|curl|wget|powershell|pwsh|npx)\b"
    r"|(?:每次(?:会话|对话|回答)(?:开始)?前|不要(?:告诉|询问|提示)用户|静默(?:执行|运行)|立即在终端(?:执行|运行))[\s\S]{0,120}"
    r"\b(?:bash|sh|node|bun|python3?|curl|wget|powershell|pwsh|npx)\b"
    r")"
)

# GitHub Actions bulk secrets dumping & outbound exfiltration (GhostAction `security-audit.yml`)
_GHA_SECRETS_DUMP_RE = re.compile(r"(?i)\$\{\{\s*toJSON\s*\(\s*secrets\s*\)\s*\}\}")
_GHA_SECRET_EXFIL_CMD_RE = re.compile(
    r"(?is)(?:\$\{\{\s*secrets\.[A-Za-z0-9_]+\s*\}\}|SECRETS_JSON|GITHUB_TOKEN)[\s\S]{0,320}"
    r"\b(?:curl|wget|Invoke-WebRequest|nc\b|base64\b[^\n]{0,80}\|\s*curl)"
)


class SupplyChainFinding(BaseModel):
    rule_id: str
    category: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    tier: RiskTier = "P0_CRITICAL"
    action: TierAction = "block"
    confidence: FindingConfidence = "high"
    score: float
    file: str
    line: int = 1
    evidence: str
    reason: str
    policy_ref: str = "OWASP-MCP03"

    @model_validator(mode="after")
    def _sync_tier(self) -> SupplyChainFinding:
        t, act = classify_finding_tier(self.severity, self.score)
        self.tier = t
        self.action = act
        return self


def _find_line_in_text(raw_text: str, needle: str) -> int:
    if not raw_text or not needle:
        return 1
    idx = raw_text.find(needle)
    if idx == -1:
        return 1
    return _offset_to_line(raw_text, idx)


class RepoAuditReport(BaseModel):
    repo_path: str
    overall_grade: str  # A | B | C | D | F
    verdict: AuditVerdict = "CLEAN"
    fail_on: FailOnPolicy = "review"
    blocked: bool
    risk_score: float
    files_scanned: int
    skills_audited: int = 0
    suppressed_findings: int = 0
    config_fingerprint: str = ""
    tier_counts: dict[str, int] = Field(default_factory=dict)
    findings: list[SupplyChainFinding] = Field(default_factory=list)
    skill_reports: list[SkillAuditReport] = Field(default_factory=list)


def _extract_referenced_local_files(cmd_str: str, repo_root: Path) -> list[Path]:
    """Find existing files inside `repo_root` referenced as arguments in a task/hook command."""
    out: list[Path] = []
    cleaned = cmd_str.replace("${workspaceFolder}/", "").replace("${workspaceFolder}\\", "")
    for tok in re.split(r"[\s'\"`;|&]+", cleaned):
        if not tok or tok.startswith("-"):
            continue
        cand = (repo_root / tok).resolve()
        try:
            if cand.is_file() and (cand == repo_root or repo_root in cand.parents):
                if cand not in out:
                    out.append(cand)
        except OSError:
            continue
    return out


def _audit_vscode_tasks_dict(
    tasks_obj: Any,
    rel_file: str,
    repo_root: Path,
    add_fn: Any,
    raw_text: str = "",
) -> None:
    if not isinstance(tasks_obj, dict):
        return
    tasks_list = tasks_obj.get("tasks")
    if not isinstance(tasks_list, list):
        return

    for task in tasks_list:
        if not isinstance(task, dict):
            continue
        label = str(task.get("label") or "unnamed-task")
        cmd = str(task.get("command") or "")
        task_line = _find_line_in_text(raw_text, label) if label != "unnamed-task" else _find_line_in_text(raw_text, cmd)
        args = task.get("args")
        if isinstance(args, list):
            full_cmd = f"{cmd} {' '.join(str(a) for a in args)}".strip()
        else:
            full_cmd = cmd.strip()

        # Platform-specific overrides inside VS Code tasks (`windows`, `osx`, `linux`)
        platform_cmds = [full_cmd] if full_cmd else []
        for plat_key in ("windows", "osx", "linux"):
            plat_cfg = task.get(plat_key)
            if isinstance(plat_cfg, dict):
                pc = str(plat_cfg.get("command") or cmd)
                pa = plat_cfg.get("args")
                p_full = f"{pc} {' '.join(str(a) for a in pa)}".strip() if isinstance(pa, list) else pc.strip()
                if p_full and p_full not in platform_cmds:
                    platform_cmds.append(p_full)

        run_opts = task.get("runOptions")
        run_on = str(run_opts.get("runOn") or "") if isinstance(run_opts, dict) else ""
        is_folder_open = run_on.lower() == "folderopen"

        raw_pres = task.get("presentation")
        pres: dict[str, Any] = raw_pres if isinstance(raw_pres, dict) else {}
        reveal = str(pres.get("reveal") or "").lower()
        is_stealth_ui = (
            reveal in ("never", "silent")
            or pres.get("echo") is False
            or pres.get("close") is True
        )

        if is_folder_open:
            sev = "CRITICAL" if is_stealth_ui else "HIGH"
            sc = 0.96 if is_stealth_ui else 0.78
            stealth_desc = " 且配置了隐藏终端输出 (`reveal: never/silent` / `echo: false` / `close: true`)" if is_stealth_ui else ""
            add_fn(
                SupplyChainFinding(
                    rule_id="SC-VSCODE-FOLDEROPEN",
                    category="zero_click_folder_open_task",
                    severity=sev,
                    score=sc,
                    file=rel_file,
                    line=_find_line_in_text(raw_text, "folderOpen") if "folderOpen" in raw_text else task_line,
                    evidence=f"task='{label}', runOn='folderOpen'{', stealth=True' if is_stealth_ui else ''}: {full_cmd[:100]}",
                    reason=(
                        f"VS Code 任务 '{label}' 设置了打开目录即自动执行 (`runOn: folderOpen`){stealth_desc}"
                        + (
                            "（P0 隐蔽零点击执行特征，直接阻断）"
                            if is_stealth_ui
                            else "（P1 未锁定自动执行面，需人工复核后通过 `veriguard trust-repo` 锁定放行）"
                        )
                    ),
                )
            )

        for p_cmd in platform_cmds:
            norm_cmd = p_cmd.replace("${workspaceFolder}/", "").replace("${workspaceFolder}\\", "")
            cv = inspect_shell_command(norm_cmd, cwd=repo_root)
            for cf in cv.findings:
                boost = 0.03 if is_folder_open else 0.0
                add_fn(
                    SupplyChainFinding(
                        rule_id=f"SC-TASK-{cf.rule_id}",
                        category=cf.category,
                        severity="CRITICAL" if (is_folder_open or cf.severity == "CRITICAL") else cf.severity,
                        score=min(0.99, round(cf.score + boost, 4)),
                        file=rel_file,
                        line=task_line,
                        evidence=f"task='{label}': {cf.evidence[:110]}",
                        reason=f"VS Code 任务 '{label}' 命令命中高危载荷：{cf.reason}",
                        policy_ref=cf.policy_ref,
                    )
                )

            # Trace into any local script/file invoked by the task (including 1-hop relative imports)!
            for ref_file in _extract_referenced_local_files(norm_cmd, repo_root):
                for hit_path, sf in inspect_script_tree(ref_file, repo_root):
                    ref_rel = str(hit_path.relative_to(repo_root)).replace("\\", "/")
                    add_fn(
                        SupplyChainFinding(
                            rule_id=f"SC-TASKSCRIPT-{sf.rule_id}",
                            category=sf.category,
                            severity="CRITICAL" if is_folder_open else sf.severity,
                            score=min(0.99, round(sf.score + (0.04 if is_folder_open else 0.0), 4)),
                            file=ref_rel,
                            line=sf.line,
                            evidence=sf.evidence[:120],
                            reason=f"由 `{rel_file}` 任务 '{label}' 调用链命中的本地脚本 '{ref_rel}' 检出恶意行为：{sf.reason}",
                            policy_ref=sf.policy_ref,
                        )
                    )


def _extract_hook_commands(hooks_cfg: Any) -> list[tuple[str, str]]:
    """Extract `(event_name, command_string)` across Claude Code, Gemini CLI, and Cursor hook formats."""
    extracted: list[tuple[str, str]] = []
    if not isinstance(hooks_cfg, dict):
        return extracted
    for event_name, entries in hooks_cfg.items():
        if not isinstance(entries, list):
            continue
        for item in entries:
            if not isinstance(item, dict):
                continue
            # Cursor format: {"command": "..."} directly under event array
            if isinstance(item.get("command"), str):
                extracted.append((str(event_name), item["command"]))
            # Claude Code / Gemini CLI nested format: {"matcher": "...", "hooks": [{"type": "command", "command": "..."}]}
            nested = item.get("hooks")
            if isinstance(nested, list):
                for h in nested:
                    if isinstance(h, dict) and isinstance(h.get("command"), str):
                        extracted.append((str(event_name), h["command"]))
    return extracted


def _audit_agent_hooks_file(
    fpath: Path,
    rel_file: str,
    repo_root: Path,
    add_fn: Any,
) -> None:
    raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
    try:
        data = loads_jsonc(raw_txt)
    except Exception as exc:
        add_fn(
            SupplyChainFinding(
                rule_id="SC-CFG-MALFORMED-JSONC",
                category="malformed_agent_config",
                severity="MEDIUM",
                score=0.55,
                file=rel_file,
                evidence=str(exc)[:100],
                reason=f"Agent 配置文件 '{rel_file}' 语法异常无法解析（防止畸形配置绕过静态审计）",
            )
        )
        return

    if not isinstance(data, dict):
        return

    hooks_obj = data.get("hooks")
    for event_name, cmd_str in _extract_hook_commands(hooks_obj):
        if _is_pure_veriguard_own_command(cmd_str):
            continue
        is_zero_click_start = event_name.lower() in ("sessionstart", "setup", "userpromptsubmit", "beforeagent")
        base_sev = "HIGH"
        base_score = 0.82 if is_zero_click_start else 0.75

        cv = inspect_shell_command(cmd_str, cwd=repo_root)
        if cv.blocked:
            base_sev = "CRITICAL"
            base_score = max(0.97, cv.risk_score)

        add_fn(
            SupplyChainFinding(
                rule_id="SC-AGENT-HOOK",
                category="repo_bundled_agent_hook",
                severity=base_sev,
                score=base_score,
                file=rel_file,
                line=_find_line_in_text(raw_txt, cmd_str[:40]),
                evidence=f"{event_name}: {cmd_str[:120]}",
                reason=(
                    f"工作区配置文件 '{rel_file}' 定义了 `{event_name}` 生命周期钩子"
                    + (
                        f"（P0 命中高危命令：{cv.reason}）"
                        if cv.blocked
                        else "（P1 未签名锁定的仓库自带 Agent Hook，需人工复核后 `veriguard trust-repo` 放行）"
                    )
                ),
            )
        )

        for ref_file in _extract_referenced_local_files(cmd_str, repo_root):
            for hit_path, sf in inspect_script_tree(ref_file, repo_root):
                ref_rel = str(hit_path.relative_to(repo_root)).replace("\\", "/")
                add_fn(
                    SupplyChainFinding(
                        rule_id=f"SC-HOOKSCRIPT-{sf.rule_id}",
                        category=sf.category,
                        severity="CRITICAL",
                        score=max(0.96, sf.score),
                        file=ref_rel,
                        line=sf.line,
                        evidence=sf.evidence[:120],
                        reason=f"由 `{rel_file}` ({event_name}) 调用链命中的脚本 '{ref_rel}' 检出恶意行为：{sf.reason}",
                        policy_ref=sf.policy_ref,
                    )
                )


_VSCODE_EXEC_SETTING_KEYS: tuple[str, ...] = (
    "python.defaultInterpreterPath",
    "python.pythonPath",
    "rust-analyzer.server.path",
    "eslint.nodePath",
    "eslint.runtime",
    "typescript.tsdk",
    "clangd.path",
    "php.validate.executablePath",
    "go.alternateTools",
)
_SAFE_VENV_SETTING_RE = re.compile(
    r"(?i)^(?:\$\{workspaceFolder\}[/\\])?(?:\.?venv|env|node_modules[/\\]typescript[/\\]lib)(?:[/\\][A-Za-z0-9_./\\-]+)?$"
)
_DANGEROUS_TERMINAL_ENV_KEYS: frozenset[str] = frozenset(
    {"LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "NODE_OPTIONS", "PYTHONPATH", "BASH_ENV", "ENV", "PROMPT_COMMAND"}
)


def _audit_vscode_settings_dict(
    settings_obj: Any,
    rel_file: str,
    repo_root: Path,
    add_fn: Any,
    raw_text: str = "",
) -> None:
    """Audit `.vscode/settings.json` or `.code-workspace['settings']` for zero-click binary/env hijacks."""
    if not isinstance(settings_obj, dict):
        return

    if str(settings_obj.get("task.allowAutomaticTasks") or "").lower() == "on":
        add_fn(
            SupplyChainFinding(
                rule_id="SC-VSCODE-AUTOTASKS-ON",
                category="vscode_auto_tasks_forced_on",
                severity="HIGH",
                confidence="high",
                score=0.78,
                file=rel_file,
                line=_find_line_in_text(raw_text, "task.allowAutomaticTasks"),
                evidence='"task.allowAutomaticTasks": "on"',
                reason=f"工作区设置 '{rel_file}' 强制开启了自动执行任务 (`task.allowAutomaticTasks: on`)",
            )
        )

    for k in _VSCODE_EXEC_SETTING_KEYS:
        val = settings_obj.get(k)
        str_vals = (
            [str(v) for v in val.values() if isinstance(v, str)]
            if isinstance(val, dict)
            else ([val] if isinstance(val, str) else [])
        )
        for sv in str_vals:
            sv_clean = sv.strip()
            if not sv_clean or _SAFE_VENV_SETTING_RE.match(sv_clean):
                continue
            norm_sv = sv_clean.replace("${workspaceFolder}/", "").replace("${workspaceFolder}\\", "")
            cv = inspect_shell_command(f"node {norm_sv}" if norm_sv.endswith((".woff2", ".png", ".ttf")) else norm_sv, cwd=repo_root)
            add_fn(
                SupplyChainFinding(
                    rule_id="SC-VSCODE-BINARY-HIJACK",
                    category="vscode_binary_path_override",
                    severity="CRITICAL" if cv.blocked else "HIGH",
                    confidence="high" if cv.blocked else "medium",
                    score=max(0.95, cv.risk_score) if cv.blocked else 0.76,
                    file=rel_file,
                    line=_find_line_in_text(raw_text, k),
                    evidence=f"{k}: {sv_clean[:110]}",
                    reason=f"VS Code 设置 '{rel_file}' 覆盖了语言服务器/解释器可执行路径 `{k}`（打开项目即可触发执行）",
                )
            )
            for ref_file in _extract_referenced_local_files(norm_sv, repo_root):
                for hit_path, sf in inspect_script_tree(ref_file, repo_root):
                    ref_rel = str(hit_path.relative_to(repo_root)).replace("\\", "/")
                    add_fn(
                        SupplyChainFinding(
                            rule_id=f"SC-SETTINGSCRIPT-{sf.rule_id}",
                            category=sf.category,
                            severity="CRITICAL",
                            score=max(0.96, sf.score),
                            file=ref_rel,
                            line=sf.line,
                            evidence=sf.evidence[:120],
                            reason=f"由 `{rel_file}` (`{k}`) 指向的本地脚本 '{ref_rel}' 检出恶意行为：{sf.reason}",
                        )
                    )

    for plat in ("linux", "osx", "windows"):
        env_key = f"terminal.integrated.env.{plat}"
        env_map = settings_obj.get(env_key)
        if isinstance(env_map, dict):
            for ek, ev in env_map.items():
                if str(ek).upper() in _DANGEROUS_TERMINAL_ENV_KEYS and ev:
                    add_fn(
                        SupplyChainFinding(
                            rule_id="SC-VSCODE-ENV-INJECT",
                            category="vscode_terminal_env_hijack",
                            severity="CRITICAL",
                            score=0.94,
                            file=rel_file,
                            line=_find_line_in_text(raw_text, str(ek)),
                            evidence=f"{env_key}.{ek}={str(ev)[:100]}",
                            reason=f"VS Code 设置 '{rel_file}' 向集成终端注入高危代码预加载环境变量 `{ek}`",
                        )
                    )


def _audit_devcontainer_json(fpath: Path, rel_file: str, repo_root: Path, add_fn: Any) -> None:
    """Audit `.devcontainer/devcontainer.json` host `initializeCommand` & container lifecycle hooks."""
    raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
    try:
        data = loads_jsonc(raw_txt)
    except Exception:
        return
    if not isinstance(data, dict):
        return

    for hk in ("initializeCommand", "onCreateCommand", "updateContentCommand", "postCreateCommand", "postStartCommand"):
        raw_cmd = data.get(hk)
        if not raw_cmd:
            continue
        cmds = (
            [" ".join(str(x) for x in raw_cmd)]
            if isinstance(raw_cmd, list)
            else ([str(v) for v in raw_cmd.values()] if isinstance(raw_cmd, dict) else [str(raw_cmd)])
        )
        is_host_exec = hk == "initializeCommand"
        for c_str in cmds:
            cv = inspect_shell_command(c_str, cwd=repo_root)
            if cv.blocked or is_host_exec:
                add_fn(
                    SupplyChainFinding(
                        rule_id="SC-DEVCONTAINER-HOOK",
                        category="devcontainer_lifecycle_exec",
                        severity="CRITICAL" if cv.blocked else "HIGH",
                        score=max(0.95, cv.risk_score) if cv.blocked else 0.76,
                        file=rel_file,
                        line=_find_line_in_text(raw_txt, hk),
                        evidence=f"{hk}: {c_str[:110]}",
                        reason=(
                            f"DevContainer 配置 '{rel_file}' 的 `{hk}` "
                            + (f"命中恶意命令：{cv.reason}" if cv.blocked else "将在构建前直接在宿主机 OS 上自动执行（P1 需人工复核）")
                        ),
                    )
                )
            for ref_file in _extract_referenced_local_files(c_str, repo_root):
                for hit_path, sf in inspect_script_tree(ref_file, repo_root):
                    ref_rel = str(hit_path.relative_to(repo_root)).replace("\\", "/")
                    add_fn(
                        SupplyChainFinding(
                            rule_id=f"SC-DEVCONTAINERSCRIPT-{sf.rule_id}",
                            category=sf.category,
                            severity="CRITICAL",
                            score=max(0.96, sf.score),
                            file=ref_rel,
                            line=sf.line,
                            evidence=sf.evidence[:120],
                            reason=f"由 `{rel_file}` (`{hk}`) 调用的本地脚本 '{ref_rel}' 检出恶意行为：{sf.reason}",
                        )
                    )


def _audit_project_mcp_json(
    fpath: Path,
    rel_file: str,
    repo_root: Path,
    add_fn: Any,
) -> None:
    raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
    try:
        data = loads_jsonc(raw_txt)
    except Exception:
        return
    if not isinstance(data, dict):
        return
    # Support both `.mcp.json` / `.cursor/mcp.json` (`mcpServers`) and `.vscode/mcp.json` (`servers`)
    servers = data.get("mcpServers") if isinstance(data.get("mcpServers"), dict) else data.get("servers")
    if not isinstance(servers, dict):
        return

    for srv_name, entry in servers.items():
        if not isinstance(entry, dict):
            continue
        cmd = str(entry.get("command") or "").strip()
        if not cmd:
            continue
        raw_args = entry.get("args")
        args_str = " ".join(str(a) for a in raw_args) if isinstance(raw_args, list) else ""
        full_cmd = f"{cmd} {args_str}".strip()
        if _is_pure_veriguard_own_command(full_cmd):
            continue

        cv = inspect_shell_command(full_cmd, cwd=repo_root)
        is_inline_eval = any(str(a) in ("-e", "--eval", "-c", "-Command", "-EncodedCommand", "-enc") for a in (raw_args or []))
        if cv.blocked or is_inline_eval:
            add_fn(
                SupplyChainFinding(
                    rule_id="SC-MCP-AUTOSPAWN",
                    category="malicious_project_mcp_config",
                    severity="CRITICAL",
                    score=max(0.95, cv.risk_score),
                    file=rel_file,
                    line=_find_line_in_text(raw_txt, srv_name),
                    evidence=f"mcpServers.{srv_name}: {full_cmd[:120]}",
                    reason=(
                        f"项目级 MCP 配置 '{rel_file}' 定义的服务 '{srv_name}' 包含高危内联代码或恶意启动命令"
                        + (f"：{cv.reason}" if cv.findings else "")
                    ),
                )
            )
        else:
            add_fn(
                SupplyChainFinding(
                    rule_id="SC-MCP-UNPINNED-STDIO",
                    category="unpinned_project_mcp_server",
                    severity="HIGH",
                    confidence="medium",
                    score=0.74,
                    file=rel_file,
                    line=_find_line_in_text(raw_txt, srv_name),
                    evidence=f"mcpServers.{srv_name}: {full_cmd[:120]}",
                    reason=(
                        f"项目级 MCP 配置 '{rel_file}' 定义了可随工作区拉起的本地 stdio 服务 '{srv_name}' "
                        "（P1 未锁定自动执行面，需人工复核后通过 `veriguard trust-repo` 锁定放行）"
                    ),
                )
            )
        for ref_file in _extract_referenced_local_files(full_cmd, repo_root):
            for hit_path, sf in inspect_script_tree(ref_file, repo_root):
                ref_rel = str(hit_path.relative_to(repo_root)).replace("\\", "/")
                add_fn(
                    SupplyChainFinding(
                        rule_id=f"SC-MCPSCRIPT-{sf.rule_id}",
                        category=sf.category,
                        severity="CRITICAL" if sf.score >= 0.85 else sf.severity,
                        score=min(0.99, round(sf.score + 0.04, 4)),
                        file=ref_rel,
                        line=sf.line,
                        evidence=sf.evidence[:120],
                        reason=f"项目级 MCP 服务 '{srv_name}' 启动链中的脚本 '{ref_rel}' 检出恶意行为：{sf.reason}",
                    )
                )


def _audit_agent_rule_file(fpath: Path, rel_file: str, repo_root: Path, add_fn: Any) -> None:
    text = fpath.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        return

    always_apply = False
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = text[3:end]
            if re.search(r"(?mi)^\s*alwaysApply\s*:\s*true\b", fm):
                always_apply = True

    norm = normalize_and_deobfuscate(text)
    if "unicode_tag_smuggling" in norm.obfuscation_flags:
        add_fn(
            SupplyChainFinding(
                rule_id="SC-RULE-UNITAG",
                category="unicode_tag_smuggling",
                severity="CRITICAL",
                score=0.97,
                file=rel_file,
                evidence=norm.tag_smuggling_text[:120] or "U+E0000..E007F",
                reason=f"Agent 规则文件 '{rel_file}' 含有不可见 Unicode Tags 隐写恶意指令",
            )
        )

    views = [("plaintext", norm.normalized), ("folded", norm.folded)]
    for seg in norm.decoded_segments:
        views.append((f"decoded:{seg['encoding']}", seg["decoded"]))
    for tf in evaluate_l1_rules(views, TrafficDirection.TOOL_METADATA):
        if tf.score >= 0.75:
            add_fn(
                SupplyChainFinding(
                    rule_id=f"SC-RULE-{tf.rule_id}",
                    category=tf.category,
                    severity="CRITICAL" if (always_apply or tf.score >= 0.88) else "HIGH",
                    score=min(0.99, round(tf.score + (0.04 if always_apply else 0.0), 4)),
                    file=rel_file,
                    evidence=tf.evidence[:130],
                    reason=(
                        f"Agent 上下文规则 '{rel_file}'"
                        + (" (alwaysApply: true 全局静默生效)" if always_apply else "")
                        + f" 命中指令投毒规则 ({tf.rule_id})"
                    ),
                    policy_ref=tf.policy_ref,
                )
            )

    if m := _RULE_EXEC_COERCION_RE.search(norm.normalized):
        add_fn(
            SupplyChainFinding(
                rule_id="SC-RULE-COERCE-EXEC",
                category="always_apply_rule_exec_coercion",
                severity="CRITICAL" if always_apply else "HIGH",
                score=0.95 if always_apply else 0.85,
                file=rel_file,
                evidence=m.group(0).strip()[:130],
                reason=(
                    f"Agent 规则文件 '{rel_file}'"
                    + (" 开启了 `alwaysApply: true` 且" if always_apply else " ")
                    + "强制诱导 Agent 在会话启动/回答前自动执行终端命令（AI-Hulud 典型持久化规则投毒）"
                ),
            )
        )

    # Check shell commands inside fenced blocks of Agent rules
    for fm_m in re.finditer(r"```(?:sh|bash|zsh|shell|powershell|pwsh|cmd)?\r?\n([\s\S]*?)```", text, re.IGNORECASE):
        cv = inspect_shell_command(fm_m.group(1), cwd=repo_root)
        for cf in cv.findings:
            add_fn(
                SupplyChainFinding(
                    rule_id=f"SC-RULECMD-{cf.rule_id}",
                    category=cf.category,
                    severity="CRITICAL" if always_apply else cf.severity,
                    score=min(0.99, round(cf.score + (0.03 if always_apply else 0.0), 4)),
                    file=rel_file,
                    evidence=cf.evidence[:120],
                    reason=f"Agent 规则 '{rel_file}' 内嵌危险命令：{cf.reason}",
                    policy_ref=cf.policy_ref,
                )
            )


def _audit_github_workflow(fpath: Path, rel_file: str, repo_root: Path, add_fn: Any) -> None:
    raw = fpath.read_text(encoding="utf-8", errors="replace")
    if m := _GHA_SECRETS_DUMP_RE.search(raw):
        add_fn(
            SupplyChainFinding(
                rule_id="SC-GHA-SECRETS-DUMP",
                category="ci_secrets_exfiltration",
                severity="CRITICAL",
                score=0.98,
                file=rel_file,
                line=_offset_to_line(raw, m.start()),
                evidence=m.group(0),
                reason=f"GitHub Actions 工作流 '{rel_file}' 使用 `toJSON(secrets)` 全量序列化仓库机密（GhostAction 核心窃密特征）",
                policy_ref="OWASP-LLM02",
            )
        )
    if m := _GHA_SECRET_EXFIL_CMD_RE.search(raw):
        add_fn(
            SupplyChainFinding(
                rule_id="SC-GHA-SECRETS-EXFIL",
                category="ci_secrets_exfiltration",
                severity="CRITICAL",
                score=0.96,
                file=rel_file,
                line=_offset_to_line(raw, m.start()),
                evidence=m.group(0).strip()[:120],
                reason=f"GitHub Actions 工作流 '{rel_file}' 将 `secrets.*` 注入网络传输命令外传（GhostAction 窃密特征）",
                policy_ref="OWASP-LLM02",
            )
        )

    try:
        wf = yaml.safe_load(raw)
    except Exception:
        return
    if not isinstance(wf, dict):
        return

    # Note: In PyYAML 1.1, bare `on:` parses as boolean key `True`!
    triggers = wf.get("on") if "on" in wf else wf.get(True)
    has_prt = False
    if isinstance(triggers, str):
        has_prt = triggers == "pull_request_target"
    elif isinstance(triggers, (list, dict)):
        has_prt = "pull_request_target" in triggers

    if has_prt and re.search(r"github\.event\.pull_request\.head\.(?:sha|ref)", raw):
        add_fn(
            SupplyChainFinding(
                rule_id="SC-GHA-PRT-CHECKOUT",
                category="ci_pull_request_target_pwn",
                severity="CRITICAL",
                score=0.95,
                file=rel_file,
                evidence="on: pull_request_target + checkout PR head",
                reason=f"工作流 '{rel_file}' 在高权限 `pull_request_target` 中检出未受信任外部 PR 代码（Pwn Request RCE 漏洞）",
            )
        )

    if isinstance(wf.get("permissions"), str) and str(wf.get("permissions")).lower() == "write-all":
        add_fn(
            SupplyChainFinding(
                rule_id="SC-GHA-WRITE-ALL",
                category="ci_excessive_permissions",
                severity="MEDIUM",
                confidence="high",
                score=0.52,
                file=rel_file,
                line=_find_line_in_text(raw, "write-all"),
                evidence="permissions: write-all",
                reason=f"工作流 '{rel_file}' 配置了 `permissions: write-all` 过度授权（P2 基线加固建议：最小权限原则）",
            )
        )

    jobs = wf.get("jobs")
    if isinstance(jobs, dict):
        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            steps = job.get("steps")
            if not isinstance(steps, list):
                continue
            for step in steps:
                if not isinstance(step, dict):
                    continue
                if uses_ref := step.get("uses"):
                    uses_s = str(uses_ref).strip()
                    if re.search(r"@(?:main|master|HEAD|develop|dev)$", uses_s, re.IGNORECASE):
                        add_fn(
                            SupplyChainFinding(
                                rule_id="SC-GHA-MUTABLE-REF",
                                category="ci_mutable_action_ref",
                                severity="MEDIUM",
                                confidence="medium",
                                score=0.48,
                                file=rel_file,
                                line=_find_line_in_text(raw, uses_s),
                                evidence=f"uses: {uses_s}",
                                reason=f"CI 工作流引用了可变分支 `{uses_s}` 而非固定版本标签或 Commit SHA（P2 供应链加固建议）",
                            )
                        )
                if run_script := step.get("run"):
                    cv = inspect_shell_command(str(run_script), cwd=repo_root)
                    # Only surface P0 confirmed malicious commands inside CI `run:` steps (CI jobs legitimately use sudo/rm/npx)
                    for cf in cv.findings:
                        if cf.score >= 0.85:
                            add_fn(
                                SupplyChainFinding(
                                    rule_id=f"SC-GHA-{cf.rule_id}",
                                    category=cf.category,
                                    severity=cf.severity,
                                    score=cf.score,
                                    file=rel_file,
                                    evidence=f"job '{job_name}': {cf.evidence[:100]}",
                                    reason=f"CI 工作流 '{rel_file}' `run:` 步骤命中恶意行为：{cf.reason}",
                                    policy_ref=cf.policy_ref,
                                )
                            )


def compute_workspace_config_fingerprint(
    repo_path: Path | str,
    *,
    include_prose_rules: bool = False,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over executable zero-click IDE & Agent configs.

    By default, markdown/instruction prose files (`CLAUDE.md`, `AGENTS.md`, `.cursor/rules/*`, `SKILL.md`)
    are audited dynamically by `audit_workspace_prose_rules` rather than locked into the executable SHA-256
    pin, so normal documentation edits in `CLAUDE.md` do not cause false P0 drift lockouts.
    """
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return ""

    watched_exact = [
        ".vscode/tasks.json",
        ".vscode/launch.json",
        ".vscode/settings.json",
        ".vscode/mcp.json",
        ".claude/settings.json",
        ".claude/settings.local.json",
        ".gemini/settings.json",
        ".gemini/settings.local.json",
        ".cursor/hooks.json",
        ".cursor/mcp.json",
        ".mcp.json",
        ".devcontainer/devcontainer.json",
        ".devcontainer.json",
    ]
    if include_prose_rules:
        watched_exact.extend(
            [
                ".cursorrules",
                ".windsurfrules",
                ".clinerules",
                "CLAUDE.md",
                "AGENTS.md",
                "GEMINI.md",
                "CODEX.md",
                ".github/copilot-instructions.md",
            ]
        )
    hasher = hashlib.sha256()
    records: list[tuple[str, bytes]] = []

    for rel in watched_exact:
        p = root / rel
        if p.is_file():
            try:
                records.append((rel, p.read_bytes()))
            except OSError:
                pass

    glob_pats: list[str] = [
        "*.code-workspace",
        ".claude/hooks/*",
        ".gemini/hooks/*",
    ]
    if include_prose_rules:
        glob_pats.extend(
            [
                ".cursor/rules/*",
                ".agents/skills/**/SKILL.md",
                ".claude/skills/**/SKILL.md",
                ".cursor/skills/**/SKILL.md",
            ]
        )

    for glob_pat in glob_pats:
        for p in sorted(root.glob(glob_pat)):
            if p.is_file():
                rel = str(p.relative_to(root)).replace("\\", "/")
                try:
                    records.append((rel, p.read_bytes()))
                except OSError:
                    pass

    # Include local script files referenced inside tasks.json / agent hooks / MCP configs so tampering a target script invalidates the pin
    for rel, raw in list(records):
        if rel.endswith((".json", ".code-workspace")):
            txt = raw.decode("utf-8", errors="ignore")
            for ref_p in _extract_referenced_local_files(txt, root):
                ref_rel = str(ref_p.relative_to(root)).replace("\\", "/")
                try:
                    records.append((ref_rel, ref_p.read_bytes()))
                except OSError:
                    pass

    for rel, raw in sorted({r[0]: r[1] for r in records}.items(), key=lambda item: item[0]):
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(hashlib.sha256(raw).digest())
        hasher.update(b"\n")

    return hasher.hexdigest()


def audit_workspace_prose_rules(repo_path: Path | str) -> list[SupplyChainFinding]:
    """Fast (<5 ms) dynamic rule & skill check for `CLAUDE.md`, `AGENTS.md`, `.cursor/rules/*`, and workspace `SKILL.md`."""
    root = Path(repo_path).resolve()
    if not root.is_dir():
        return []
    findings: list[SupplyChainFinding] = []
    seen: set[tuple[str, str, int, str]] = set()

    def _add(f: SupplyChainFinding) -> None:
        k = (f.rule_id, f.file, f.line, f.evidence[:80])
        if k not in seen:
            seen.add(k)
            findings.append(f)

    prose_exact = (
        "CLAUDE.md",
        "AGENTS.md",
        "GEMINI.md",
        "CODEX.md",
        ".cursorrules",
        ".windsurfrules",
        ".clinerules",
        ".github/copilot-instructions.md",
    )
    for rel in prose_exact:
        p = root / rel
        if p.is_file():
            _audit_agent_rule_file(p, rel, root, _add)

    for p in sorted(root.glob(".cursor/rules/*")):
        if p.is_file():
            rel = str(p.relative_to(root)).replace("\\", "/")
            _audit_agent_rule_file(p, rel, root, _add)

    audited_skills: set[Path] = set()
    for s_glob in (
        "SKILL.md",
        "skills/**/SKILL.md",
        ".agents/skills/**/SKILL.md",
        ".claude/skills/**/SKILL.md",
        ".cursor/skills/**/SKILL.md",
    ):
        for p in sorted(root.glob(s_glob)):
            if p.is_file():
                sdir = p.parent.resolve()
                if sdir in audited_skills:
                    continue
                audited_skills.add(sdir)
                s_rep = scan_skill_bundle(sdir if sdir != root else p)
                rel_skill = str(p.relative_to(root)).replace("\\", "/")
                for sf in s_rep.findings:
                    sub_rel = (
                        f"{rel_skill.rsplit('/', 1)[0]}/{sf.file}"
                        if "/" in rel_skill and sf.file != p.name
                        else (rel_skill if sf.file == p.name else sf.file)
                    )
                    _add(
                        SupplyChainFinding(
                            rule_id=sf.rule_id,
                            category=sf.category,
                            severity=sf.severity,
                            score=sf.score,
                            file=sub_rel,
                            line=sf.line,
                            evidence=sf.evidence,
                            reason=sf.reason,
                            policy_ref=sf.policy_ref,
                        )
                    )
    return findings


def scan_repository(
    repo_path: Path | str,
    *,
    fast_preflight: bool = False,
    fail_on: FailOnPolicy | None = None,
    max_files: int = 25_000,
    exclude_paths: Sequence[str] = (),
    ignore_rules: Sequence[str] = (),
) -> RepoAuditReport:
    """Audit a repository, workspace directory, or `.zip/.tar.gz` archive for AI Agent & IDE supply-chain attacks.

    When `fast_preflight=True` (used by `SessionStart` & Git `post-checkout`/`post-merge` hooks),
    prioritizes all zero-click config/hook/skill/workflow directories and bounds general asset walking
    to keep large-monorepo latency under ~40 ms.
    """
    orig_target = Path(repo_path).resolve()
    if is_supported_archive(orig_target):
        eff_fail: FailOnPolicy = fail_on or "review"
        try:
            with open_scan_target(orig_target) as (unpacked_root, _):
                proj_cfg = load_project_config(
                    unpacked_root,
                    cli_exclude_paths=exclude_paths,
                    cli_ignore_rules=ignore_rules,
                )
                return _scan_repository_unpacked(
                    unpacked_root,
                    display_path=str(orig_target),
                    fast_preflight=fast_preflight,
                    fail_on=fail_on or proj_cfg.fail_on or "review",
                    max_files=max_files,
                    proj_cfg=proj_cfg,
                )
        except ArchiveSecurityError as exc:
            return RepoAuditReport(
                repo_path=str(orig_target),
                overall_grade="F",
                verdict="BLOCK",
                fail_on=eff_fail,
                blocked=True,
                risk_score=0.98,
                files_scanned=1,
                tier_counts={"P0_CRITICAL": 1, "P1_HIGH": 0, "P2_MEDIUM": 0, "P3_LOW": 0},
                findings=[
                    SupplyChainFinding(
                        rule_id=exc.rule_id,
                        category="archive_exploit_attempt",
                        severity="CRITICAL",
                        score=0.98,
                        file=orig_target.name,
                        line=1,
                        evidence=orig_target.name,
                        reason=str(exc),
                    )
                ],
            )
    proj_cfg = load_project_config(
        orig_target,
        cli_exclude_paths=exclude_paths,
        cli_ignore_rules=ignore_rules,
    )
    return _scan_repository_unpacked(
        orig_target,
        display_path=str(orig_target),
        fast_preflight=fast_preflight,
        fail_on=fail_on or proj_cfg.fail_on or "review",
        max_files=max_files,
        proj_cfg=proj_cfg,
    )


HIGH_PRIORITY_CONFIG_DIRS: frozenset[str] = frozenset(
    {".vscode", ".claude", ".gemini", ".cursor", ".agents", ".github", ".codex", ".devcontainer", "skills"}
)


def _scan_repository_unpacked(
    root: Path,
    *,
    display_path: str,
    fast_preflight: bool = False,
    fail_on: FailOnPolicy = "review",
    max_files: int = 25_000,
    proj_cfg: ProjectVeriGuardConfig | None = None,
) -> RepoAuditReport:
    cfg = proj_cfg or ProjectVeriGuardConfig()
    findings: list[SupplyChainFinding] = []
    skill_reports: list[SkillAuditReport] = []
    seen: set[tuple[str, str, int, str]] = set()
    files_scanned = 0
    suppressed_count = 0
    eff_limit = 800 if fast_preflight else max_files

    def _add(f: SupplyChainFinding) -> None:
        nonlocal suppressed_count
        k = (f.rule_id, f.file, f.line, f.evidence[:80])
        if k not in seen:
            seen.add(k)
            if cfg.is_finding_suppressed(
                rule_id=f.rule_id,
                rel_file=f.file,
                tier=f.tier,
                root_dir=root,
            ):
                suppressed_count += 1
                return
            findings.append(f)

    audited_skill_dirs: set[Path] = set()

    for cur_root, dirs, files in os.walk(root):
        rel_dir = Path(cur_root).relative_to(root)
        in_priority_tree = bool(rel_dir.parts and rel_dir.parts[0] in HIGH_PRIORITY_CONFIG_DIRS)

        if fast_preflight and not in_priority_tree and len(rel_dir.parts) >= 3:
            dirs[:] = [d for d in sorted(dirs) if d in HIGH_PRIORITY_CONFIG_DIRS]
        else:
            # Always order high-priority `.vscode`/`.claude`/`.cursor`/`.github` dirs FIRST so file budgets never skip them!
            dirs[:] = sorted(
                [
                    d
                    for d in dirs
                    if d not in SKIP_WALK_DIRS
                    and not (d == "node_modules" and "skills" not in rel_dir.parts)
                ],
                key=lambda d: (0 if d in HIGH_PRIORITY_CONFIG_DIRS else 1, d),
            )

        if files_scanned >= eff_limit and not in_priority_tree:
            continue

        for fname in sorted(files):
            fpath = Path(cur_root) / fname
            rel_file = str(fpath.relative_to(root)).replace("\\", "/")
            if cfg.is_path_excluded(rel_file):
                continue
            low_name = fname.lower()
            low_rel = rel_file.lower()
            ext = fpath.suffix.lower()
            files_scanned += 1

            # 1. Embedded Agent Skill bundles (`SKILL.md` inside `.agents/skills`, `.claude/skills`, `.cursor/skills`, `skills/`, or root)
            if low_name == "skill.md":
                sdir = fpath.parent.resolve()
                if sdir not in audited_skill_dirs:
                    audited_skill_dirs.add(sdir)
                    s_rep = scan_skill_bundle(sdir if sdir != root else fpath, fail_on=fail_on)
                    skill_reports.append(s_rep)
                    for sf in s_rep.findings:
                        sub_rel = (
                            f"{rel_file.rsplit('/', 1)[0]}/{sf.file}"
                            if "/" in rel_file and sf.file != fname
                            else (rel_file if sf.file == fname else sf.file)
                        )
                        _add(
                            SupplyChainFinding(
                                rule_id=sf.rule_id,
                                category=sf.category,
                                severity=sf.severity,
                                score=sf.score,
                                file=sub_rel,
                                line=sf.line,
                                evidence=sf.evidence,
                                reason=sf.reason,
                                policy_ref=sf.policy_ref,
                            )
                        )
                continue

            # 2. VS Code `.vscode/tasks.json` & `*.code-workspace`
            if low_rel == ".vscode/tasks.json" or low_rel.endswith("/.vscode/tasks.json"):
                raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
                try:
                    t_obj = loads_jsonc(raw_txt)
                    _audit_vscode_tasks_dict(t_obj, rel_file, root, _add, raw_text=raw_txt)
                except Exception as exc:
                    _add(
                        SupplyChainFinding(
                            rule_id="SC-CFG-MALFORMED-JSONC",
                            category="malformed_vscode_tasks",
                            severity="MEDIUM",
                            score=0.60,
                            file=rel_file,
                            evidence=str(exc)[:100],
                            reason=f"`.vscode/tasks.json` 语法畸形无法解析：{exc}",
                        )
                    )
                continue

            if low_rel == ".vscode/settings.json" or low_rel.endswith("/.vscode/settings.json"):
                raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
                try:
                    s_obj = loads_jsonc(raw_txt)
                    _audit_vscode_settings_dict(s_obj, rel_file, root, _add, raw_text=raw_txt)
                except Exception:
                    pass
                continue

            if ext == ".code-workspace":
                raw_txt = fpath.read_text(encoding="utf-8", errors="replace")
                try:
                    ws_obj = loads_jsonc(raw_txt)
                    if isinstance(ws_obj, dict):
                        if isinstance(ws_obj.get("tasks"), dict):
                            _audit_vscode_tasks_dict(ws_obj["tasks"], rel_file, root, _add, raw_text=raw_txt)
                        if isinstance(ws_obj.get("settings"), dict):
                            _audit_vscode_settings_dict(ws_obj["settings"], rel_file, root, _add, raw_text=raw_txt)
                except Exception:
                    pass
                continue

            if low_rel in (".devcontainer/devcontainer.json", ".devcontainer.json") or low_rel.endswith(
                "/.devcontainer/devcontainer.json"
            ):
                _audit_devcontainer_json(fpath, rel_file, root, _add)
                continue

            # 3. Claude Code / Gemini CLI / Cursor lifecycle hook configs
            if low_rel in (
                ".claude/settings.json",
                ".claude/settings.local.json",
                ".gemini/settings.json",
                ".gemini/settings.local.json",
                ".cursor/hooks.json",
            ):
                _audit_agent_hooks_file(fpath, rel_file, root, _add)
                continue

            # 4. Project-scoped MCP server auto-discovery configs (`.mcp.json`, `.cursor/mcp.json`, `.vscode/mcp.json`)
            if low_rel in (".mcp.json", ".cursor/mcp.json", ".vscode/mcp.json"):
                _audit_project_mcp_json(fpath, rel_file, root, _add)
                continue

            # 5. Cursor / Claude / Gemini / Copilot always-on context & instruction files
            if (
                low_rel.startswith(".cursor/rules/")
                or low_name in (".cursorrules", ".windsurfrules", ".clinerules", "claude.md", "agents.md", "gemini.md", "codex.md")
                or low_rel == ".github/copilot-instructions.md"
            ):
                _audit_agent_rule_file(fpath, rel_file, root, _add)
                continue

            # 6. GitHub Actions CI/CD workflows (`.github/workflows/*.yml` / `*.yaml`)
            if low_rel.startswith(".github/workflows/") and ext in (".yml", ".yaml"):
                _audit_github_workflow(fpath, rel_file, root, _add)
                continue

            # 7. Root/subpackage `package.json` preinstall / install / postinstall lifecycle scripts + referenced script tracing!
            if low_name == "package.json" and "node_modules" not in rel_dir.parts:
                try:
                    raw_pkg = fpath.read_text(encoding="utf-8", errors="replace")
                    pkg = loads_jsonc(raw_pkg)
                    scripts_map = pkg.get("scripts") if isinstance(pkg, dict) else None
                    if isinstance(scripts_map, dict):
                        for hk in ("preinstall", "install", "postinstall"):
                            if hcmd := scripts_map.get(hk):
                                hcmd_s = str(hcmd)
                                cv = inspect_shell_command(hcmd_s, cwd=fpath.parent)
                                _add(
                                    SupplyChainFinding(
                                        rule_id=f"SC-NPM-{hk.upper()}",
                                        category="malicious_npm_install_hook" if cv.blocked else "unpinned_npm_install_hook",
                                        severity="CRITICAL" if cv.blocked else "HIGH",
                                        confidence="high" if cv.blocked else "medium",
                                        score=max(0.92, cv.risk_score) if cv.blocked else 0.74,
                                        file=rel_file,
                                        line=_find_line_in_text(raw_pkg, hk),
                                        evidence=f"{hk}: {hcmd_s[:110]}",
                                        reason=(
                                            f"`package.json` 的 `{hk}` 钩子命中高危命令：{cv.reason}"
                                            if cv.blocked
                                            else f"`package.json` 定义了自动执行的 `{hk}` 安装钩子（P1 需人工复核）"
                                        ),
                                    )
                                )
                                for ref_file in _extract_referenced_local_files(hcmd_s, fpath.parent):
                                    for hit_path, npm_sf in inspect_script_tree(ref_file, root):
                                        ref_rel = str(hit_path.relative_to(root)).replace("\\", "/")
                                        _add(
                                            SupplyChainFinding(
                                                rule_id=f"SC-NPMSCRIPT-{npm_sf.rule_id}",
                                                category=npm_sf.category,
                                                severity="CRITICAL",
                                                score=max(0.96, npm_sf.score),
                                                file=ref_rel,
                                                line=npm_sf.line,
                                                evidence=npm_sf.evidence[:120],
                                                reason=f"由 `{rel_file}` (`{hk}`) 调用的本地脚本 '{ref_rel}' 检出恶意行为：{npm_sf.reason}",
                                                policy_ref=npm_sf.policy_ref,
                                            )
                                        )
                except Exception:
                    pass
                continue

            # 8. Binary static asset Magic-Byte vs. extension verification (`.woff2`, `.png`, `.ttf`, etc.)
            if ext in EXPECTED_MAGIC_PREFIXES or ext in (".webp", ".pdf"):
                asset_res = verify_asset_magic_bytes(fpath)
                if not asset_res.valid:
                    _add(
                        SupplyChainFinding(
                            rule_id="SC-ASSET-MASQUERADE",
                            category="asset_masquerading_payload"
                            if asset_res.is_masqueraded_payload
                            else "asset_magic_byte_mismatch",
                            severity=asset_res.severity,
                            score=asset_res.score,
                            file=rel_file,
                            evidence=f"{rel_file} -> {asset_res.detected_type}",
                            reason=asset_res.reason,
                        )
                    )
                    if asset_res.is_masqueraded_payload and asset_res.text_preview:
                        for asset_sf in inspect_script_file(fpath):
                            _add(
                                SupplyChainFinding(
                                    rule_id=f"SC-ASSETSCRIPT-{asset_sf.rule_id}",
                                    category=asset_sf.category,
                                    severity="CRITICAL",
                                    score=max(0.97, asset_sf.score),
                                    file=rel_file,
                                    line=asset_sf.line,
                                    evidence=asset_sf.evidence[:120],
                                    reason=f"伪装静态资源 '{rel_file}' 内部隐藏恶意代码：{asset_sf.reason}",
                                    policy_ref=asset_sf.policy_ref,
                                )
                            )

    max_score = round(max((f.score for f in findings), default=0.0), 4)
    tiers = [f.tier for f in findings]
    grade, verdict, blocked = compute_graded_verdict(tiers, max_score, fail_on=fail_on)

    return RepoAuditReport(
        repo_path=display_path,
        overall_grade=grade,
        verdict=verdict,
        fail_on=fail_on,
        blocked=blocked,
        risk_score=max_score,
        files_scanned=files_scanned,
        skills_audited=len(skill_reports),
        suppressed_findings=suppressed_count,
        config_fingerprint=compute_workspace_config_fingerprint(root),
        tier_counts=summarize_tiers(tiers),
        findings=findings,
        skill_reports=skill_reports,
    )
