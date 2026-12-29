"""Project-level `.veriguard.yaml` & `.veriguardignore` configuration loader and safe rule filter.

Security design invariant:
An untrusted repository could commit a malicious `.veriguard.yaml` attempting to silence VeriGuard
(`exclude_paths: ["*"]`, `ignore_rules: ["*"]`). Therefore:
1. Zero-click IDE/Agent execution surfaces (`.vscode/*`, `.claude/*`, `.cursor/*`, `.gemini/*`,
   `.devcontainer/*`, `.mcp.json`, `*.code-workspace`) CANNOT be skipped via in-repo `exclude_paths`
   or `.veriguardignore`.
2. `P0_CRITICAL` findings CANNOT be suppressed by in-repo `ignore_rules` or unhashed `allow_rules`;
   in-repo `allow_rules` may only suppress a finding on a protected/P0 target when an exact file
   `sha256` digest matches, or when the operator explicitly passes CLI `--ignore-rule` / `--exclude`.
"""

from __future__ import annotations

import fnmatch
import hashlib
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import yaml
from pydantic import BaseModel, Field

from veriguard.security.tiering import FailOnPolicy

NON_EXCLUDABLE_ZERO_CLICK_PREFIXES: tuple[str, ...] = (
    ".vscode/",
    ".claude/",
    ".cursor/",
    ".gemini/",
    ".devcontainer/",
    ".github/workflows/",
)
NON_EXCLUDABLE_ZERO_CLICK_FILES: frozenset[str] = frozenset(
    {
        ".mcp.json",
        ".devcontainer.json",
        ".cursorrules",
        ".windsurfrules",
        ".clinerules",
        "claude.md",
        "agents.md",
        "gemini.md",
        "codex.md",
        "package.json",
        ".veriguard.yaml",
        ".veriguard.yml",
        ".veriguardignore",
    }
)


def _strip_dot_slash(path_str: str) -> str:
    """Strip leading `./` segments WITHOUT stripping leading dots from dotfiles like `.vscode`."""
    return re.sub(r"^(?:\./)+", "", path_str.strip().replace("\\", "/"))


def is_protected_zero_click_path(rel_posix: str) -> bool:
    low = _strip_dot_slash(rel_posix).lower()
    if low in NON_EXCLUDABLE_ZERO_CLICK_FILES or low.endswith((".code-workspace", "/package.json")):
        return True
    if low == ".github/copilot-instructions.md":
        return True
    return any(low.startswith(pref) for pref in NON_EXCLUDABLE_ZERO_CLICK_PREFIXES)


def _match_posix_glob(rel_posix: str, pattern: str) -> bool:
    norm_rel = _strip_dot_slash(rel_posix)
    norm_pat = _strip_dot_slash(pattern)
    if not norm_pat:
        return False
    if norm_pat.endswith("/"):
        prefix = norm_pat.rstrip("/")
        return norm_rel == prefix or norm_rel.startswith(prefix + "/")
    if fnmatch.fnmatch(norm_rel, norm_pat):
        return True
    p_obj = PurePosixPath(norm_rel)
    if p_obj.match(norm_pat):
        return True
    if "/**" in norm_pat:
        base_prefix = norm_pat.split("/**", 1)[0].rstrip("/")
        if base_prefix and (norm_rel == base_prefix or norm_rel.startswith(base_prefix + "/")):
            return True
    return False


class ScopedRuleAllowEntry(BaseModel):
    rule_id: str
    path: str = "*"
    sha256: str = ""
    reason: str = ""


class ProjectVeriGuardConfig(BaseModel):
    version: str = "1"
    fail_on: FailOnPolicy | None = None
    exclude_paths: list[str] = Field(default_factory=list)
    ignore_rules: list[str] = Field(default_factory=list)
    allow_rules: list[ScopedRuleAllowEntry] = Field(default_factory=list)
    # Operator CLI overrides are trusted (unlike in-repo config inside an untrusted target)
    cli_exclude_paths: list[str] = Field(default_factory=list)
    cli_ignore_rules: list[str] = Field(default_factory=list)

    def is_path_excluded(self, rel_posix: str) -> bool:
        norm = _strip_dot_slash(rel_posix)
        for pat in self.cli_exclude_paths:
            if _match_posix_glob(norm, pat):
                return True
        if is_protected_zero_click_path(norm):
            return False
        return any(_match_posix_glob(norm, pat) for pat in self.exclude_paths)

    def is_finding_suppressed(
        self,
        *,
        rule_id: str,
        rel_file: str,
        tier: str,
        root_dir: Path | None = None,
    ) -> bool:
        norm_file = _strip_dot_slash(rel_file)
        # 1. Explicit operator CLI --ignore-rule always applies
        for pat in self.cli_ignore_rules:
            if fnmatch.fnmatchcase(rule_id, pat.strip()):
                return True

        # 2. In-repo `ignore_rules` applies ONLY to non-P0 findings on non-protected paths
        if tier != "P0_CRITICAL" and not is_protected_zero_click_path(norm_file):
            for pat in self.ignore_rules:
                if fnmatch.fnmatchcase(rule_id, pat.strip()):
                    return True

        # 3. Scoped `allow_rules`: P0 or protected zero-click files require matching SHA-256 file pin
        requires_hash = tier == "P0_CRITICAL" or is_protected_zero_click_path(norm_file)
        file_hash_cache: str | None = None
        for entry in self.allow_rules:
            if not fnmatch.fnmatchcase(rule_id, entry.rule_id.strip()):
                continue
            if entry.path != "*" and not _match_posix_glob(norm_file, entry.path):
                continue
            expected_sha = entry.sha256.strip().lower()
            if expected_sha.startswith("sha256:"):
                expected_sha = expected_sha[7:]
            if requires_hash and not expected_sha:
                continue
            if expected_sha:
                if root_dir is None:
                    continue
                if file_hash_cache is None:
                    target_f = (root_dir / norm_file).resolve()
                    try:
                        if target_f.is_file() and (target_f == root_dir or root_dir in target_f.parents):
                            file_hash_cache = hashlib.sha256(target_f.read_bytes()).hexdigest().lower()
                        else:
                            file_hash_cache = ""
                    except OSError:
                        file_hash_cache = ""
                if file_hash_cache != expected_sha:
                    continue
            return True
        return False


DEFAULT_VERIGUARD_YAML_TEMPLATE = """\
# VeriGuard Project Supply-Chain & CI Configuration (.veriguard.yaml)
# Note: Zero-click IDE/Agent execution configs (.vscode/*, .claude/*, .cursor/*, .mcp.json)
# cannot be globally excluded and require SHA-256 pinning (`sha256`) in `allow_rules` or `veriguard trust-repo`.
version: "1"

# Default threshold when `--fail-on` is not specified on CLI:
#   block  = exit non-zero only on P0_CRITICAL confirmed malicious payloads (recommended for CI)
#   review = exit non-zero on P0_CRITICAL + P1_HIGH unpinned auto-execution surfaces (default local pre-open)
#   warn   = exit non-zero on P0_CRITICAL + P1_HIGH + P2_MEDIUM hardening warnings
fail_on: "review"

# Non-zero-click paths to skip during `veriguard scan-repo` (also reads `.veriguardignore` if present)
exclude_paths:
  - "tests/fixtures/**"
  - "docs/examples/**"

# Non-P0 hardening rule IDs to silence globally in this repository (e.g. "SC-GHA-MUTABLE-REF")
ignore_rules: []

# Scoped rule suppressions (use `sha256` to safely pin reviewed `.mcp.json` / `.vscode/tasks.json` in CI)
allow_rules: []
# Example:
#   - rule_id: "SC-MCP-UNPINNED-STDIO"
#     path: ".mcp.json"
#     sha256: "<sha256-of-.mcp.json>"
#     reason: "Reviewed internal docs MCP server"
"""


def load_project_config(
    root: Path | str,
    *,
    cli_exclude_paths: Sequence[str] = (),
    cli_ignore_rules: Sequence[str] = (),
) -> ProjectVeriGuardConfig:
    """Load `.veriguard.yaml` / `.veriguard.yml` and `.veriguardignore` from `root` if present."""
    root_path = Path(root).resolve()
    base_dir = root_path if root_path.is_dir() else root_path.parent

    raw_data: dict[str, object] = {}
    for cfg_name in (".veriguard.yaml", ".veriguard.yml"):
        cfg_file = base_dir / cfg_name
        if cfg_file.is_file():
            try:
                loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8", errors="replace"))
                if isinstance(loaded, dict):
                    raw_data = loaded
            except Exception:
                raw_data = {}
            break

    cfg = ProjectVeriGuardConfig.model_validate(raw_data) if raw_data else ProjectVeriGuardConfig()

    ignore_file = base_dir / ".veriguardignore"
    if ignore_file.is_file():
        try:
            for line in ignore_file.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#") and stripped not in cfg.exclude_paths:
                    cfg.exclude_paths.append(stripped)
        except OSError:
            pass

    cfg.cli_exclude_paths = [p.strip() for p in cli_exclude_paths if p and p.strip()]
    cfg.cli_ignore_rules = [r.strip() for r in cli_ignore_rules if r and r.strip()]
    return cfg
