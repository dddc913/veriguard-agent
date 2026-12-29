"""Pre-open Workspace & Agent Skill Supply-Chain Security Analyzer.

Counters real-world AI coding agent & developer workstation supply-chain threats:
- LeaderboardCoup (`skills.sh`): Cross-file `SKILL.md` -> script call-graph, bundled `node_modules`/binaries,
  two-stage loaders (`surge.sh`, raw IPs), WSL `/mnt/c` credential theft, and self-deleting scripts.
- AI-Hulud: Zero-click `.claude` / `.gemini` `SessionStart` hooks, `.cursor/rules` `alwaysApply` poisoning,
  project `.mcp.json` auto-spawn servers, and worm token harvesting.
- GhostAction x PolinRider: `.vscode/tasks.json` `folderOpen` + hidden terminal presentation,
  script payloads masquerading as `.woff2`/image assets (magic-byte mismatch), cron persistence, and CI secret exfil.
"""

from __future__ import annotations

from veriguard.supply_chain.archive_sandbox import (
    ArchiveSecurityError,
    is_supported_archive,
    open_scan_target,
)
from veriguard.supply_chain.host_auditor import (
    GitHookSummary,
    HostAuditReport,
    install_git_supply_chain_hooks,
    scan_local_agent_host,
    uninstall_git_supply_chain_hooks,
)
from veriguard.supply_chain.magic_bytes import AssetCheckResult, verify_asset_magic_bytes
from veriguard.supply_chain.project_config import (
    DEFAULT_VERIGUARD_YAML_TEMPLATE,
    ProjectVeriGuardConfig,
    ScopedRuleAllowEntry,
    load_project_config,
)
from veriguard.supply_chain.repo_scanner import (
    RepoAuditReport,
    SupplyChainFinding,
    audit_workspace_prose_rules,
    compute_workspace_config_fingerprint,
    scan_repository,
)
from veriguard.supply_chain.sarif import to_sarif_report
from veriguard.supply_chain.skill_analyzer import SkillAuditReport, scan_skill_bundle

__all__ = [
    "DEFAULT_VERIGUARD_YAML_TEMPLATE",
    "ArchiveSecurityError",
    "AssetCheckResult",
    "GitHookSummary",
    "HostAuditReport",
    "ProjectVeriGuardConfig",
    "RepoAuditReport",
    "ScopedRuleAllowEntry",
    "SkillAuditReport",
    "SupplyChainFinding",
    "audit_workspace_prose_rules",
    "compute_workspace_config_fingerprint",
    "install_git_supply_chain_hooks",
    "is_supported_archive",
    "load_project_config",
    "open_scan_target",
    "scan_local_agent_host",
    "scan_repository",
    "scan_skill_bundle",
    "to_sarif_report",
    "uninstall_git_supply_chain_hooks",
    "verify_asset_magic_bytes",
]
