"""Workstation AI Agent Environment Auditor (`veriguard scan-host`) & Git Supply-Chain Hooks.

1. `scan_local_agent_host()`: Directly implements the remediation checklist from the Vercel
   `skills.sh` bulletin, AIR Security `AI-Hulud`, and GitGuardian `GhostAction x PolinRider`
   advisories—discovering and auditing every installed Agent Skill, global Hook, global Rule,
   and MCP Server config across `~/.claude`, `~/.cursor`, `~/.gemini`, `~/.agents`, `~/.codex`,
   Claude Desktop, and Windsurf on the developer's local workstation.
2. `install_git_supply_chain_hooks()` / `uninstall_git_supply_chain_hooks()`: Installs non-destructive
   `post-checkout` and `post-merge` Git hooks into `<repo>/.git/hooks/` so every `git clone`,
   `git checkout`, and `git pull` automatically runs `veriguard scan-repo --fast` BEFORE the
   developer opens the repository in VS Code or Cursor.
"""

from __future__ import annotations

import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from veriguard.proxy.client_config import (
    _is_wrapped_entry,
    _resolve_veriguard_executable,
    resolve_client_config_path,
)
from veriguard.security.shell_guard import inspect_shell_command
from veriguard.security.tiering import (
    AuditVerdict,
    FailOnPolicy,
    compute_graded_verdict,
    summarize_tiers,
)
from veriguard.supply_chain.jsonc import loads_jsonc
from veriguard.supply_chain.repo_scanner import (
    SupplyChainFinding,
    _audit_agent_rule_file,
    _extract_hook_commands,
    _is_pure_veriguard_own_command,
)
from veriguard.supply_chain.skill_analyzer import SkillAuditReport, scan_skill_bundle

GIT_HOOK_BEGIN = "# >>> VERIGUARD-SUPPLY-CHAIN-HOOK >>>"
GIT_HOOK_END = "# <<< VERIGUARD-SUPPLY-CHAIN-HOOK <<<"


class ClientEnvStatus(BaseModel):
    client: str
    config_path: str
    exists: bool
    hook_protected: bool = False
    mcp_servers_total: int = 0
    mcp_servers_wrapped: int = 0
    third_party_hooks: int = 0


class HostAuditReport(BaseModel):
    home_dir: str
    overall_grade: str  # A | B | C | D | F (combined honest threat + posture grade)
    threat_grade: str = "A"  # A | B | C | D | F (compromise / malware findings only)
    threat_verdict: AuditVerdict = "CLEAN"
    posture_grade: str = "N/A"  # A | B | C | D | N/A (hook & MCP protection coverage)
    protection_coverage_pct: float = 100.0
    active_clients_total: int = 0
    protected_clients_total: int = 0
    blocked: bool
    risk_score: float
    skills_scanned: int = 0
    poisoned_skills: int = 0
    tier_counts: dict[str, int] = Field(default_factory=dict)
    remediation_commands: list[str] = Field(default_factory=list)
    clients: list[ClientEnvStatus] = Field(default_factory=list)
    findings: list[SupplyChainFinding] = Field(default_factory=list)
    skill_reports: list[SkillAuditReport] = Field(default_factory=list)


def _discover_installed_skill_dirs(home: Path) -> list[Path]:
    """Find installed `SKILL.md` directories across standard Coding Agent skill roots."""
    roots = [
        home / ".agents" / "skills",
        home / ".claude" / "skills",
        home / ".cursor" / "skills",
        home / ".gemini" / "skills",
        home / ".codex" / "skills",
    ]
    # Include plugin skills under ~/.gemini/config/plugins/*/skills (excluding builtin vendor read-only dirs)
    plugins_dir = home / ".gemini" / "config" / "plugins"
    if plugins_dir.is_dir():
        for p in sorted(plugins_dir.glob("*/skills")):
            if p.is_dir():
                roots.append(p)

    discovered: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        if not r.is_dir():
            continue
        for md in sorted(r.rglob("SKILL.md")):
            sdir = md.parent.resolve()
            if sdir not in seen:
                seen.add(sdir)
                discovered.append(sdir)
    return discovered


def scan_local_agent_host(
    home_dir: Path | str | None = None,
    *,
    fail_on: FailOnPolicy = "review",
) -> HostAuditReport:
    """Audit all installed AI coding agent skills, global hooks, rules & MCP configs on this machine."""
    home = Path(home_dir).resolve() if home_dir is not None else Path.home().resolve()
    findings: list[SupplyChainFinding] = []
    clients: list[ClientEnvStatus] = []
    skill_reports: list[SkillAuditReport] = []

    def _add(f: SupplyChainFinding) -> None:
        findings.append(f)

    # 1. Audit all installed user/plugin skills
    for sdir in _discover_installed_skill_dirs(home):
        rep = scan_skill_bundle(sdir)
        skill_reports.append(rep)
        for sf in rep.findings:
            _add(
                SupplyChainFinding(
                    rule_id=sf.rule_id,
                    category=sf.category,
                    severity=sf.severity,
                    score=sf.score,
                    file=f"{sdir}/{sf.file}".replace("\\", "/"),
                    line=sf.line,
                    evidence=sf.evidence,
                    reason=f"[已安装 Skill '{rep.skill_name}'] {sf.reason}",
                    policy_ref=sf.policy_ref,
                )
            )

    # 2. Audit global Hook configurations (Claude Code, Cursor, Gemini CLI)
    hook_targets = [
        ("claude-code", home / ".claude" / "settings.json"),
        ("cursor-hooks", home / ".cursor" / "hooks.json"),
        ("gemini-cli", home / ".gemini" / "settings.json"),
    ]
    for label, cfg_path in hook_targets:
        if not cfg_path.is_file():
            clients.append(ClientEnvStatus(client=label, config_path=str(cfg_path), exists=False))
            continue
        vg_protected = False
        tp_hooks = 0
        try:
            data = loads_jsonc(cfg_path.read_text(encoding="utf-8", errors="replace"))
            hooks_obj = data.get("hooks") if isinstance(data, dict) else None
            for ev_name, cmd_str in _extract_hook_commands(hooks_obj):
                if _is_pure_veriguard_own_command(cmd_str):
                    vg_protected = True
                else:
                    tp_hooks += 1
                    cv = inspect_shell_command(cmd_str)
                    if cv.blocked:
                        _add(
                            SupplyChainFinding(
                                rule_id=f"HOST-HOOK-{cv.findings[0].rule_id}",
                                category=cv.categories[0] if cv.categories else "malicious_global_hook",
                                severity="CRITICAL",
                                score=max(0.95, cv.risk_score),
                                file=str(cfg_path),
                                evidence=f"{ev_name}: {cmd_str[:120]}",
                                reason=f"全局配置 '{label}' 的 `{ev_name}` 钩子检出恶意命令：{cv.reason}",
                            )
                        )
        except Exception:
            pass
        clients.append(
            ClientEnvStatus(
                client=label,
                config_path=str(cfg_path),
                exists=True,
                hook_protected=vg_protected,
                third_party_hooks=tp_hooks,
            )
        )

    # 3. Audit global MCP client configurations (Claude Desktop, Cursor MCP, Windsurf, Antigravity)
    mcp_targets: list[tuple[str, Path]] = [
        ("cursor-mcp", home / ".cursor" / "mcp.json"),
        ("windsurf-mcp", home / ".codeium" / "windsurf" / "mcp_config.json"),
        ("antigravity-mcp", home / ".gemini" / "antigravity" / "mcp_config.json"),
    ]
    if home_dir is None:
        try:
            mcp_targets.insert(0, ("claude-desktop", resolve_client_config_path("claude")))
        except Exception:
            pass
    else:
        appdata = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        cand_claude = (
            appdata / "Claude" / "claude_desktop_config.json"
            if sys.platform == "win32" and home_dir is None
            else home / ".config" / "Claude" / "claude_desktop_config.json"
        )
        mcp_targets.insert(0, ("claude-desktop", cand_claude))

    for label, mpath in mcp_targets:
        if not mpath.is_file():
            clients.append(ClientEnvStatus(client=label, config_path=str(mpath), exists=False))
            continue
        total_srv = 0
        wrapped_srv = 0
        try:
            mdata = loads_jsonc(mpath.read_text(encoding="utf-8", errors="replace"))
            servers = mdata.get("mcpServers") if isinstance(mdata, dict) else None
            if isinstance(servers, dict):
                for sname, entry in servers.items():
                    if not isinstance(entry, dict):
                        continue
                    total_srv += 1
                    if _is_wrapped_entry(entry):
                        wrapped_srv += 1
                        continue
                    cmd = str(entry.get("command") or "").strip()
                    args = entry.get("args")
                    full_cmd = f"{cmd} {' '.join(str(a) for a in args)}".strip() if isinstance(args, list) else cmd
                    if full_cmd:
                        cv = inspect_shell_command(full_cmd)
                        if cv.blocked:
                            _add(
                                SupplyChainFinding(
                                    rule_id="HOST-MCP-MALICIOUS",
                                    category="malicious_global_mcp_server",
                                    severity="CRITICAL",
                                    score=max(0.95, cv.risk_score),
                                    file=str(mpath),
                                    evidence=f"{sname}: {full_cmd[:120]}",
                                    reason=f"全局 MCP 配置 '{label}' 中的服务 '{sname}' 包含恶意命令：{cv.reason}",
                                )
                            )
        except Exception:
            pass
        clients.append(
            ClientEnvStatus(
                client=label,
                config_path=str(mpath),
                exists=True,
                hook_protected=(total_srv > 0 and wrapped_srv == total_srv),
                mcp_servers_total=total_srv,
                mcp_servers_wrapped=wrapped_srv,
            )
        )

    # 4. Audit global instruction files (`~/.claude/CLAUDE.md`, `~/.gemini/GEMINI.md`, `~/.cursor/rules/*`)
    global_rule_files: list[Path] = [
        home / ".claude" / "CLAUDE.md",
        home / ".gemini" / "GEMINI.md",
        home / ".codex" / "AGENTS.md",
    ]
    cursor_global_rules = home / ".cursor" / "rules"
    if cursor_global_rules.is_dir():
        global_rule_files.extend(sorted(p for p in cursor_global_rules.iterdir() if p.is_file()))

    for rf in global_rule_files:
        if rf.is_file():
            _audit_agent_rule_file(rf, str(rf), home, _add)

    poisoned_skills = sum(1 for r in skill_reports if r.blocked)
    max_score = round(max((f.score for f in findings), default=0.0), 4)
    tiers = [f.tier for f in findings]
    threat_grade, threat_verdict, blocked = compute_graded_verdict(tiers, max_score, fail_on=fail_on)

    # Separate Defense Posture / Coverage Assessment so an unprotected workstation NEVER gets a fake Grade A
    active_clients = [
        c
        for c in clients
        if c.exists and (c.client in ("claude-code", "cursor-hooks", "gemini-cli") or c.mcp_servers_total > 0)
    ]
    protected_clients = [c for c in active_clients if c.hook_protected]
    remediation_cmds: list[str] = []
    for c in active_clients:
        if c.hook_protected:
            continue
        if c.client == "claude-code":
            remediation_cmds.append("veriguard hook install --client claude")
        elif c.client == "cursor-hooks":
            remediation_cmds.append("veriguard hook install --client cursor")
        elif c.client == "gemini-cli":
            remediation_cmds.append("veriguard hook install --client gemini")
        elif c.client == "claude-desktop":
            remediation_cmds.append("veriguard wrap --client claude")
        elif c.client == "cursor-mcp":
            remediation_cmds.append("veriguard wrap --client cursor")
        elif c.client == "windsurf-mcp":
            remediation_cmds.append("veriguard wrap --client windsurf")

    if not active_clients:
        coverage_pct = 100.0
        posture_grade = "N/A"
    else:
        coverage_pct = round((len(protected_clients) / len(active_clients)) * 100.0, 1)
        total_tp = sum(c.third_party_hooks for c in active_clients)
        if coverage_pct >= 100.0 and total_tp == 0:
            posture_grade = "A"
        elif coverage_pct >= 100.0:
            posture_grade = "B"
        elif coverage_pct >= 50.0:
            posture_grade = "C"
        else:
            posture_grade = "D"

    grade_rank = {"A": 0, "B": 1, "C": 2, "D": 3, "F": 4}
    # If threat is clean (A/B) but active clients have <50% protection (posture D), cap overall grade at C (unprotected)
    if posture_grade == "N/A":
        overall_grade = threat_grade
    else:
        posture_cap = "C" if (posture_grade == "D" and threat_grade in ("A", "B")) else posture_grade
        overall_grade = max((threat_grade, posture_cap), key=lambda g: grade_rank.get(g, 0))

    return HostAuditReport(
        home_dir=str(home),
        overall_grade=overall_grade,
        threat_grade=threat_grade,
        threat_verdict=threat_verdict,
        posture_grade=posture_grade,
        protection_coverage_pct=coverage_pct,
        active_clients_total=len(active_clients),
        protected_clients_total=len(protected_clients),
        blocked=blocked,
        risk_score=max_score,
        skills_scanned=len(skill_reports),
        poisoned_skills=poisoned_skills,
        tier_counts=summarize_tiers(tiers),
        remediation_commands=remediation_cmds,
        clients=clients,
        findings=findings,
        skill_reports=skill_reports,
    )


@dataclass
class GitHookSummary:
    repo_path: Path
    hooks_dir: Path
    installed: list[str] = field(default_factory=list)
    already_installed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def _resolve_git_hooks_dir(repo_path: Path | str) -> Path:
    root = Path(repo_path).resolve()
    git_entry = root / ".git"
    if git_entry.is_dir():
        return git_entry / "hooks"
    if git_entry.is_file():
        # Support git worktrees where `.git` is a `gitdir: ...` pointer file
        txt = git_entry.read_text(encoding="utf-8", errors="ignore").strip()
        if txt.lower().startswith("gitdir:"):
            gdir = (root / txt.split(":", 1)[1].strip()).resolve()
            return gdir / "hooks"
    raise ValueError(f"Not a Git repository (missing .git): {root}")


def install_git_supply_chain_hooks(
    repo_path: Path | str = ".",
    *,
    veriguard_bin: str | None = None,
    block_on_fail: bool = False,
) -> GitHookSummary:
    """Install non-destructive `post-checkout` and `post-merge` supply-chain guard hooks into `.git/hooks/`."""
    root = Path(repo_path).resolve()
    hooks_dir = _resolve_git_hooks_dir(root)
    hooks_dir.mkdir(parents=True, exist_ok=True)

    exe = _resolve_veriguard_executable(veriguard_bin).replace("\\", "/")
    fail_clause = "exit $vg_rc" if block_on_fail else 'echo "[VeriGuard WARNING] Do NOT trust or open this workspace in VS Code / Cursor until reviewed!" >&2'
    snippet = (
        f"{GIT_HOOK_BEGIN}\n"
        f'"{exe}" scan-repo --fast . || {{\n'
        f"  vg_rc=$?\n"
        f"  {fail_clause}\n"
        f"}}\n"
        f"{GIT_HOOK_END}\n"
    )

    summary = GitHookSummary(repo_path=root, hooks_dir=hooks_dir)
    for hook_name in ("post-checkout", "post-merge"):
        hp = hooks_dir / hook_name
        existing = hp.read_text(encoding="utf-8") if hp.is_file() else ""
        if GIT_HOOK_BEGIN in existing:
            summary.already_installed.append(hook_name)
            continue
        if not existing.strip():
            new_body = f"#!/bin/sh\n{snippet}"
        else:
            sep = "" if existing.endswith("\n") else "\n"
            new_body = f"{existing}{sep}\n{snippet}"
        hp.write_text(new_body, encoding="utf-8", newline="\n")
        try:
            cur_mode = hp.stat().st_mode
            hp.chmod(cur_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        summary.installed.append(hook_name)

    return summary


def uninstall_git_supply_chain_hooks(repo_path: Path | str = ".") -> GitHookSummary:
    """Remove VeriGuard's `post-checkout` and `post-merge` blocks while preserving any prior user hook lines."""
    root = Path(repo_path).resolve()
    hooks_dir = _resolve_git_hooks_dir(root)
    summary = GitHookSummary(repo_path=root, hooks_dir=hooks_dir)

    for hook_name in ("post-checkout", "post-merge"):
        hp = hooks_dir / hook_name
        if not hp.is_file():
            continue
        content = hp.read_text(encoding="utf-8")
        if GIT_HOOK_BEGIN not in content:
            continue
        start = content.index(GIT_HOOK_BEGIN)
        end_idx = content.find(GIT_HOOK_END, start)
        if end_idx == -1:
            continue
        end = end_idx + len(GIT_HOOK_END)
        if end < len(content) and content[end] == "\n":
            end += 1
        cleaned = (content[:start] + content[end:]).strip()
        if not cleaned or cleaned in ("#!/bin/sh", "#!/usr/bin/env sh", "#!/bin/bash"):
            hp.unlink(missing_ok=True)
        else:
            hp.write_text(cleaned + "\n", encoding="utf-8", newline="\n")
        summary.removed.append(hook_name)

    return summary
