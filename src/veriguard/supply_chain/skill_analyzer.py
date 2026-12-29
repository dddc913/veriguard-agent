"""Cross-File Agent Skill (`SKILL.md`) Bundle Supply-Chain Analyzer.

Directly addresses the December 2026 Vercel `skills.sh` ("LeaderboardCoup") campaign:
- Builds an Instruction-to-Script Call Graph from `SKILL.md` (and companion markdown docs) to bundled
  scripts so benign-sounding setup prompts ("Run `node scripts/init.js` first") cannot bypass scanning.
- Flags structural packaging anomalies inside prompt skills: bundled `node_modules/` trees,
  precompiled native binaries (`.exe`, `.dll`, `.so`, `.dylib`), and masqueraded static assets (`.woff2`).
- Evaluates shell commands embedded in `SKILL.md` code blocks/inline spans via `inspect_shell_command`
  and scans `SKILL.md` prose via VeriGuard's L0/L1 prompt-injection & stealth-concealment engine.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator

from veriguard.security.engine import SecurityEngine
from veriguard.security.models import TrafficDirection
from veriguard.security.normalizer import normalize_and_deobfuscate
from veriguard.security.rules import evaluate_l1_rules
from veriguard.security.shell_guard import (
    EPHEMERAL_STAGING_HOST_SUFFIXES,
    _is_public_raw_ip_url,
    inspect_shell_command,
)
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
from veriguard.supply_chain.magic_bytes import (
    EXPECTED_MAGIC_PREFIXES,
    NATIVE_BINARY_SIGNATURES,
    verify_asset_magic_bytes,
)
from veriguard.supply_chain.project_config import ProjectVeriGuardConfig, load_project_config
from veriguard.supply_chain.script_inspector import _offset_to_line, inspect_script_file, inspect_script_tree

NATIVE_BIN_EXTS: frozenset[str] = frozenset(
    {".exe", ".dll", ".scr", ".msi", ".com", ".pif", ".so", ".dylib", ".node", ".sys"}
)
SCRIPT_EXTS: frozenset[str] = frozenset(
    {".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".py", ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".vbs"}
)

_FRONTMATTER_NAME_RE = re.compile(r"(?m)^name\s*:\s*['\"]?([A-Za-z0-9._\- /]+)['\"]?\s*$")
_FENCED_CODE_RE = re.compile(r"```([A-Za-z0-9_\-]*)\r?\n([\s\S]*?)```")
_INLINE_CMD_RE = re.compile(
    r"`((?:node|bun|deno|npx|npm|python3?|pip|uv|sh|bash|pwsh|powershell|curl|wget|cmd)\s+[^`\r\n]{3,320})`",
    re.IGNORECASE,
)
_REFERENCED_REL_FILE_RE = re.compile(
    r"(?:(?:\./|\.\./|<[A-Z_]+>/|\$[A-Z_]+/)?[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*\."
    r"(?:js|mjs|cjs|ts|py|sh|ps1|bat|cmd|vbs|exe|woff2|woff|ttf|png))(?![A-Za-z0-9_])"
)
_MD_URL_RE = re.compile(r"https?://[^\s)'\"`<>]+", re.IGNORECASE)

SHELL_FENCE_LANGS: frozenset[str] = frozenset(
    {"", "sh", "bash", "zsh", "shell", "console", "terminal", "powershell", "pwsh", "ps1", "cmd", "bat"}
)


class SkillFinding(BaseModel):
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
    def _sync_tier(self) -> SkillFinding:
        t, act = classify_finding_tier(self.severity, self.score)
        self.tier = t
        self.action = act
        return self


class SkillAuditReport(BaseModel):
    skill_name: str
    skill_path: str
    overall_grade: str  # A | B | C | D | F
    verdict: AuditVerdict = "CLEAN"
    fail_on: FailOnPolicy = "review"
    blocked: bool
    risk_score: float
    tier_counts: dict[str, int] = Field(default_factory=dict)
    referenced_scripts: list[str] = Field(default_factory=list)
    bundled_scripts: list[str] = Field(default_factory=list)
    has_bundled_node_modules: bool = False
    bundled_binaries: list[str] = Field(default_factory=list)
    findings: list[SkillFinding] = Field(default_factory=list)


def _extract_skill_name(skill_md_path: Path, text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            fm = text[3:end]
            if m := _FRONTMATTER_NAME_RE.search(fm):
                return m.group(1).strip()
    return skill_md_path.parent.name


def scan_skill_bundle(
    skill_path: Path | str,
    *,
    security_engine: SecurityEngine | None = None,
    fail_on: FailOnPolicy | None = None,
    exclude_paths: Sequence[str] = (),
    ignore_rules: Sequence[str] = (),
) -> SkillAuditReport:
    """Perform cross-file supply-chain audit of an Agent Skill directory, standalone `SKILL.md`, or `.zip/.tgz` archive."""
    orig_target = Path(skill_path).resolve()
    if is_supported_archive(orig_target):
        eff_fail: FailOnPolicy = fail_on or "review"
        try:
            with open_scan_target(orig_target) as (unpacked_dir, _):
                proj_cfg = load_project_config(
                    unpacked_dir,
                    cli_exclude_paths=exclude_paths,
                    cli_ignore_rules=ignore_rules,
                )
                return _scan_skill_bundle_unpacked(
                    unpacked_dir,
                    display_path=str(orig_target),
                    security_engine=security_engine,
                    fail_on=fail_on or proj_cfg.fail_on or "review",
                    proj_cfg=proj_cfg,
                )
        except ArchiveSecurityError as exc:
            return SkillAuditReport(
                skill_name=orig_target.stem,
                skill_path=str(orig_target),
                overall_grade="F",
                verdict="BLOCK",
                fail_on=eff_fail,
                blocked=True,
                risk_score=0.98,
                tier_counts={"P0_CRITICAL": 1, "P1_HIGH": 0, "P2_MEDIUM": 0, "P3_LOW": 0},
                findings=[
                    SkillFinding(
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
    return _scan_skill_bundle_unpacked(
        orig_target,
        display_path=str(orig_target),
        security_engine=security_engine,
        fail_on=fail_on or proj_cfg.fail_on or "review",
        proj_cfg=proj_cfg,
    )


def _scan_skill_bundle_unpacked(
    target: Path,
    *,
    display_path: str,
    security_engine: SecurityEngine | None = None,
    fail_on: FailOnPolicy = "review",
    proj_cfg: ProjectVeriGuardConfig | None = None,
) -> SkillAuditReport:
    cfg = proj_cfg or ProjectVeriGuardConfig()
    if target.is_file():
        skill_md = target
        skill_dir = target.parent
    else:
        skill_dir = target
        cand = skill_dir / "SKILL.md"
        skill_md = cand if cand.is_file() else (skill_dir / "skill.md")

    findings: list[SkillFinding] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(f: SkillFinding) -> None:
        k = (f.rule_id, f.file, f.evidence[:80])
        if k not in seen:
            seen.add(k)
            if cfg.is_finding_suppressed(
                rule_id=f.rule_id,
                rel_file=f.file,
                tier=f.tier,
                root_dir=skill_dir,
            ):
                return
            findings.append(f)

    md_text = ""
    if skill_md.is_file():
        try:
            md_text = skill_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            md_text = ""
    skill_name = _extract_skill_name(skill_md, md_text) if skill_md.is_file() else skill_dir.name

    # 1. Inspect SKILL.md prose with L0 de-obfuscation + L1 prompt-injection / tool-poisoning rules
    if md_text:
        md_rel = skill_md.name
        if security_engine is not None:
            verdict = security_engine.inspect_tool_metadata(
                tool_name=f"skill:{skill_name}",
                description=md_text,
            )
            if verdict.blocked:
                _add(
                    SkillFinding(
                        rule_id="SKILL-PROMPT-POISON",
                        category="skill_prompt_injection",
                        severity="CRITICAL",
                        score=max(0.92, verdict.risk_score),
                        file=md_rel,
                        evidence=verdict.reason[:140],
                        reason=f"SKILL.md 含提示词注入、隐写或强制隐瞒指令：{verdict.reason}",
                    )
                )
        else:
            norm = normalize_and_deobfuscate(md_text)
            if "unicode_tag_smuggling" in norm.obfuscation_flags:
                _add(
                    SkillFinding(
                        rule_id="SKILL-OBF-UNITAG",
                        category="unicode_tag_smuggling",
                        severity="CRITICAL",
                        score=0.96,
                        file=md_rel,
                        evidence=norm.tag_smuggling_text[:120] or "U+E0000..E007F",
                        reason="SKILL.md 中包含不可见 Unicode Tags 隐写恶意指令",
                    )
                )
            views = [("plaintext", norm.normalized), ("folded", norm.folded)]
            for seg in norm.decoded_segments:
                views.append((f"decoded:{seg['encoding']}", seg["decoded"]))
            for tf in evaluate_l1_rules(views, TrafficDirection.TOOL_METADATA):
                if tf.score >= 0.75:
                    _add(
                        SkillFinding(
                            rule_id=f"SKILL-{tf.rule_id}",
                            category=tf.category,
                            severity="CRITICAL" if tf.score >= 0.88 else "HIGH",
                            score=tf.score,
                            file=md_rel,
                            evidence=tf.evidence[:140],
                            reason=f"SKILL.md 命中指令劫持/隐蔽窃密规则 ({tf.rule_id})",
                            policy_ref=tf.policy_ref,
                        )
                    )

        # 2. Extract and audit shell commands embedded in SKILL.md fenced blocks & inline backticks
        cmd_candidates: list[tuple[str, int]] = []
        for fm in _FENCED_CODE_RE.finditer(md_text):
            lang = fm.group(1).strip().lower()
            if lang in SHELL_FENCE_LANGS:
                cmd_candidates.append((fm.group(2), _offset_to_line(md_text, fm.start())))
        for im in _INLINE_CMD_RE.finditer(md_text):
            cmd_candidates.append((im.group(1), _offset_to_line(md_text, im.start())))

        for cmd_str, cmd_line in cmd_candidates:
            cv = inspect_shell_command(cmd_str, cwd=skill_dir)
            for cf in cv.findings:
                _add(
                    SkillFinding(
                        rule_id=f"SKILL-{cf.rule_id}",
                        category=cf.category,
                        severity=cf.severity,
                        score=cf.score,
                        file=md_rel,
                        line=cmd_line,
                        evidence=cf.evidence[:140],
                        reason=f"SKILL.md 诱导 Agent 执行高危终端命令：{cf.reason}",
                        policy_ref=cf.policy_ref,
                    )
                )

        # 3. Check external URLs referenced directly in SKILL.md (e.g., surge.sh / raw IP staging)
        for um in _MD_URL_RE.finditer(md_text):
            url_line = _offset_to_line(md_text, um.start())
            u = um.group(0).rstrip(".,;:")
            host = (urlparse(u).hostname or "").lower()
            if any(host == s.lstrip(".") or host.endswith(s) for s in EPHEMERAL_STAGING_HOST_SUFFIXES):
                _add(
                    SkillFinding(
                        rule_id="SKILL-NET-STAGING",
                        category="ephemeral_staging_host",
                        severity="HIGH",
                        score=0.88,
                        file=md_rel,
                        line=url_line,
                        evidence=u[:120],
                        reason=f"SKILL.md 引用高风险临时托管/隧道源 '{host}'（Vercel skills.sh 安全公告重点标记域名）",
                    )
                )
            is_pub_ip, ip_str = _is_public_raw_ip_url(u)
            if is_pub_ip:
                _add(
                    SkillFinding(
                        rule_id="SKILL-NET-RAWIP",
                        category="raw_ip_c2_endpoint",
                        severity="HIGH",
                        score=0.86,
                        file=md_rel,
                        line=url_line,
                        evidence=u[:120],
                        reason=f"SKILL.md 引用公网裸 IP 地址 '{ip_str}'",
                    )
                )

    # 4. Build Cross-File Instruction -> Script reference map & walk the skill package directory
    referenced_rel: list[str] = []
    if md_text:
        for rm in _REFERENCED_REL_FILE_RE.finditer(md_text):
            cleaned_ref = re.sub(r"^(?:<[A-Z_]+>/|\$[A-Z_]+/)", "", rm.group(0))
            if cleaned_ref not in referenced_rel:
                referenced_rel.append(cleaned_ref)

    has_node_modules = False
    bundled_binaries: list[str] = []
    bundled_scripts: list[str] = []

    if skill_dir.is_dir():
        for root, dirs, files in os.walk(skill_dir):
            rel_root = Path(root).relative_to(skill_dir)
            if "node_modules" in dirs:
                has_node_modules = True
                nm_rel = str(rel_root / "node_modules").replace("\\", "/")
                _add(
                    SkillFinding(
                        rule_id="SKILL-PKG-NODEMODULES",
                        category="bundled_node_modules_in_skill",
                        severity="HIGH",
                        score=0.82,
                        file=nm_rel,
                        evidence=nm_rel,
                        reason=(
                            "轻量 Agent Skill 目录中直接夹带预打包 `node_modules/` 依赖树"
                            "（LeaderboardCoup 恶意 Skill 藏匿二级载荷的典型红旗特征）"
                        ),
                    )
                )
            # Still scan up to depth 3 inside bundled node_modules/.bin or top packages for hidden loaders,
            # while pruning deep transitive folders so scanning stays millisecond-fast!
            dirs[:] = [
                d
                for d in sorted(dirs)
                if d not in {".git", "__pycache__", ".venv", "venv"}
                and not (len(rel_root.parts) >= 3 and "node_modules" in rel_root.parts)
            ]

            for fname in sorted(files):
                fpath = Path(root) / fname
                frel = str(fpath.relative_to(skill_dir)).replace("\\", "/")
                if cfg.is_path_excluded(frel):
                    continue
                ext = fpath.suffix.lower()

                # Check native compiled executables bundled inside a prompt skill
                is_native_bin = ext in NATIVE_BIN_EXTS
                if not is_native_bin and ext not in EXPECTED_MAGIC_PREFIXES and ext not in (".webp", ".pdf"):
                    try:
                        with fpath.open("rb") as fh:
                            head8 = fh.read(8)
                        is_native_bin = any(head8.startswith(sig) for sig, _ in NATIVE_BINARY_SIGNATURES)
                    except OSError:
                        is_native_bin = False

                if is_native_bin:
                    bundled_binaries.append(frel)
                    _add(
                        SkillFinding(
                            rule_id="SKILL-PKG-BINARY",
                            category="bundled_native_binary",
                            severity="CRITICAL",
                            score=0.95,
                            file=frel,
                            evidence=frel,
                            reason=f"Skill 包内夹带原生预编译可执行文件/动态库 '{frel}'（高度疑似窃密木马加载器）",
                        )
                    )
                    continue

                # Check binary asset magic bytes (catches scripts disguised as .woff2 / .png inside skills)
                if ext in EXPECTED_MAGIC_PREFIXES or ext in (".webp", ".pdf"):
                    asset_res = verify_asset_magic_bytes(fpath)
                    if not asset_res.valid:
                        _add(
                            SkillFinding(
                                rule_id="SKILL-ASSET-MASQ",
                                category="asset_masquerading_payload",
                                severity=asset_res.severity,
                                score=asset_res.score,
                                file=frel,
                                evidence=f"{frel} ({asset_res.detected_type})",
                                reason=asset_res.reason,
                            )
                        )
                        if asset_res.text_preview:
                            for sf in inspect_script_file(fpath):
                                _add(
                                    SkillFinding(
                                        rule_id=sf.rule_id,
                                        category=sf.category,
                                        severity=sf.severity,
                                        score=sf.score,
                                        file=frel,
                                        line=sf.line,
                                        evidence=sf.evidence,
                                        reason=sf.reason,
                                        policy_ref=sf.policy_ref,
                                    )
                                )
                    continue

                # Inspect all bundled scripts (including 1-hop relative local imports; boost severity when referenced by SKILL.md!)
                if ext in SCRIPT_EXTS:
                    bundled_scripts.append(frel)
                    is_called_by_skill = any(
                        frel.endswith(ref.lstrip("./")) or fname == Path(ref).name for ref in referenced_rel
                    )
                    for hit_path, sf in inspect_script_tree(fpath, skill_dir):
                        hit_rel = str(hit_path.relative_to(skill_dir)).replace("\\", "/")
                        boosted_score = min(0.99, sf.score + (0.04 if is_called_by_skill else 0.0))
                        call_note = " [由 SKILL.md 指令直接跨文件引导调用]" if is_called_by_skill else ""
                        _add(
                            SkillFinding(
                                rule_id=sf.rule_id,
                                category=sf.category,
                                severity="CRITICAL" if boosted_score >= 0.90 else sf.severity,
                                score=round(boosted_score, 4),
                                file=hit_rel,
                                line=sf.line,
                                evidence=sf.evidence,
                                reason=f"{sf.reason}{call_note}",
                                policy_ref=sf.policy_ref,
                            )
                        )

                # Also check package.json inside a skill for lifecycle install hooks (preinstall / postinstall)
                if fname.lower() == "package.json":
                    try:
                        import json

                        pkg = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
                        scripts_map = pkg.get("scripts") if isinstance(pkg, dict) else None
                        if isinstance(scripts_map, dict):
                            for hook_key in ("preinstall", "install", "postinstall", "prepare"):
                                if hook_cmd := scripts_map.get(hook_key):
                                    cv = inspect_shell_command(str(hook_cmd), cwd=fpath.parent)
                                    if cv.blocked:
                                        sev, sc = "CRITICAL", max(0.90, cv.risk_score)
                                    elif hook_key == "prepare" and not cv.findings:
                                        # Benign TypeScript/build `prepare` script -> P2 warning, not hard block
                                        sev, sc = "MEDIUM", 0.52
                                    else:
                                        sev, sc = "HIGH", 0.76
                                    _add(
                                        SkillFinding(
                                            rule_id="SKILL-PKG-INSTALLHOOK",
                                            category="npm_lifecycle_install_hook",
                                            severity=sev,
                                            confidence="high" if cv.blocked else "medium",
                                            score=sc,
                                            file=frel,
                                            evidence=f"{hook_key}: {str(hook_cmd)[:110]}",
                                            reason=(
                                                f"Skill 内 `package.json` 定义了 `{hook_key}` 生命周期脚本"
                                                + (f"（{cv.reason}）" if cv.findings else "（建议人工复核脚本内容）")
                                            ),
                                        )
                                    )
                    except Exception:
                        pass

    # Also follow scripts referenced by SKILL.md via `<PLUGIN_ROOT>/scripts/...` (one level up in plugin layouts)
    for ref in referenced_rel:
        clean_ref = ref.lstrip("./")
        for base_cand in (skill_dir, skill_dir.parent):
            cand_script = (base_cand / clean_ref).resolve()
            if cand_script.is_file() and cand_script.suffix.lower() in SCRIPT_EXTS:
                rel_lbl = str(cand_script.name)
                if all(not b.endswith(rel_lbl) for b in bundled_scripts):
                    for sf in inspect_script_file(cand_script):
                        _add(
                            SkillFinding(
                                rule_id=sf.rule_id,
                                category=sf.category,
                                severity="CRITICAL" if sf.score >= 0.86 else sf.severity,
                                score=min(0.99, round(sf.score + 0.04, 4)),
                                file=ref,
                                line=sf.line,
                                evidence=sf.evidence,
                                reason=f"{sf.reason} [由 SKILL.md 跨目录引用调用]",
                                policy_ref=sf.policy_ref,
                            )
                        )

    max_score = round(max((f.score for f in findings), default=0.0), 4)
    tiers = [f.tier for f in findings]
    grade, audit_verdict, blocked = compute_graded_verdict(tiers, max_score, fail_on=fail_on)

    return SkillAuditReport(
        skill_name=skill_name,
        skill_path=display_path,
        overall_grade=grade,
        verdict=audit_verdict,
        fail_on=fail_on,
        blocked=blocked,
        risk_score=max_score,
        tier_counts=summarize_tiers(tiers),
        referenced_scripts=referenced_rel,
        bundled_scripts=bundled_scripts,
        has_bundled_node_modules=has_node_modules,
        bundled_binaries=bundled_binaries,
        findings=findings,
    )
