"""Unified Risk & Enforcement Tiering and Sandbox Assurance Model for VeriGuard.

Eliminates binary "everything is malware vs. everything is Grade A" distortions by defining:
1. Four calibrated Risk & Action Tiers (`P0_CRITICAL` -> `P3_LOW` + `CLEAN`):
   - `P0_CRITICAL` (`block`): Confirmed malicious payload, exploit primitive, stealth auto-exec,
     credential theft, persistence, C2, tainted dynamic eval, or SHA-256 trust-pin drift.
   - `P1_HIGH` (`review` / `ask`): High-risk unpinned capability or grey-zone operation without
     overt malware indicators (e.g. visible `folderOpen` build task, repo-bundled `.mcp.json`
     stdio server, `npx -y` unpinned execution, `rm -rf`, `git push --force`, `sudo`).
   - `P2_MEDIUM` (`warn`): Hardening & hygiene advisories (e.g. `package.json` `prepare` build
     script, mutable CI action refs, `write-all` workflow permissions, malformed JSONC).
   - `P3_LOW` (`info`) & `CLEAN` (`allow`): Informational notes or clean.
2. Three explicit Sandbox Assurance Tiers (`T1_OS_KERNEL`, `T2_RUNTIME_AUDITED`, `T3_DEGRADED_ENV_ONLY`)
   so callers always know whether network/filesystem isolation is enforced by an OS kernel
   primitive or by in-process Python/Node runtime hooks (and never silently run unmanaged native
   binaries with fake `--no-network` claims).
"""

from __future__ import annotations

from typing import Literal

RiskTier = Literal["P0_CRITICAL", "P1_HIGH", "P2_MEDIUM", "P3_LOW", "CLEAN"]
TierAction = Literal["block", "review", "warn", "info", "allow"]
AuditVerdict = Literal["BLOCK", "REVIEW_REQUIRED", "WARN", "CLEAN"]
FailOnPolicy = Literal["block", "review", "warn"]
FindingConfidence = Literal["high", "medium", "low"]

SandboxAssuranceTier = Literal[
    "T1_OS_KERNEL",
    "T2_RUNTIME_AUDITED",
    "T3_DEGRADED_ENV_ONLY",
]
NetworkEnforcementMode = Literal[
    "kernel_netns",
    "kernel_seatbelt",
    "userspace_runtime_hook",
    "blocked_unmanaged_binary",
    "degraded_unrestricted",
    "disabled",
]


def classify_finding_tier(severity: str, score: float) -> tuple[RiskTier, TierAction]:
    """Map `(severity, score)` deterministically to `(RiskTier, TierAction)`."""
    sev = (severity or "").upper()
    if sev == "CRITICAL" or score >= 0.85:
        return "P0_CRITICAL", "block"
    if sev == "HIGH" or score >= 0.65:
        return "P1_HIGH", "review"
    if sev == "MEDIUM" or score >= 0.40:
        return "P2_MEDIUM", "warn"
    if score > 0.0:
        return "P3_LOW", "info"
    return "CLEAN", "allow"


def summarize_tiers(tiers: list[RiskTier]) -> dict[str, int]:
    """Count findings across `P0_CRITICAL`, `P1_HIGH`, `P2_MEDIUM`, and `P3_LOW`."""
    counts = {
        "P0_CRITICAL": 0,
        "P1_HIGH": 0,
        "P2_MEDIUM": 0,
        "P3_LOW": 0,
    }
    for t in tiers:
        if t in counts:
            counts[t] += 1
    return counts


def compute_graded_verdict(
    tiers: list[RiskTier],
    max_score: float,
    *,
    fail_on: FailOnPolicy = "review",
) -> tuple[str, AuditVerdict, bool]:
    """Compute `(overall_grade, verdict, blocked)` from finding tiers and operator `fail_on` policy.

    Grades:
      - `F` (`BLOCK`): >=1 `P0_CRITICAL` finding (confirmed malicious / high-certainty exploit).
      - `D` (`REVIEW_REQUIRED`): >=1 `P1_HIGH` finding (unpinned auto-exec surface or risky capability).
      - `C` (`WARN`): >=1 `P2_MEDIUM` hygiene/hardening warning.
      - `B` (`CLEAN`): Only `P3_LOW` informational notes.
      - `A` (`CLEAN`): Zero findings.

    `blocked` honors `fail_on`:
      - `fail_on="block"`: Only `BLOCK` (`P0_CRITICAL`, Grade `F`) sets `blocked=True` (ideal for CI pipelines).
      - `fail_on="review"` (default): `BLOCK` and unpinned `REVIEW_REQUIRED` (`P0` + `P1`) set `blocked=True`
        (fail-closed pre-open admission until reviewed & pinned via `veriguard trust-repo`).
      - `fail_on="warn"`: `BLOCK`, `REVIEW_REQUIRED`, and `WARN` (`P0` + `P1` + `P2`) set `blocked=True`.
    """
    counts = summarize_tiers(tiers)
    if counts["P0_CRITICAL"] > 0 or max_score >= 0.85:
        grade = "F"
        verdict: AuditVerdict = "BLOCK"
    elif counts["P1_HIGH"] > 0 or max_score >= 0.65:
        grade = "D"
        verdict = "REVIEW_REQUIRED"
    elif counts["P2_MEDIUM"] > 0 or max_score >= 0.40:
        grade = "C"
        verdict = "WARN"
    elif counts["P3_LOW"] > 0 or max_score > 0.0:
        grade = "B"
        verdict = "CLEAN"
    else:
        grade = "A"
        verdict = "CLEAN"

    if fail_on == "block":
        blocked = verdict == "BLOCK"
    elif fail_on == "warn":
        blocked = verdict in ("BLOCK", "REVIEW_REQUIRED", "WARN")
    else:
        blocked = verdict in ("BLOCK", "REVIEW_REQUIRED")

    return grade, verdict, blocked
