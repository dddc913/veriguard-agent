"""OASIS SARIF 2.1.0 Report Serializer for GitHub Code Scanning & IDE Integration."""

from __future__ import annotations

from typing import Any

from veriguard import __version__
from veriguard.supply_chain.repo_scanner import RepoAuditReport
from veriguard.supply_chain.skill_analyzer import SkillAuditReport

SARIF_SCHEMA_URL = "https://json.schemastore.org/sarif-2.1.0.json"

_SEVERITY_TO_SARIF_LEVEL: dict[str, str] = {
    "CRITICAL": "error",
    "HIGH": "error",
    "MEDIUM": "warning",
    "LOW": "note",
}

_SEVERITY_TO_CVSS_STR: dict[str, str] = {
    "CRITICAL": "9.5",
    "HIGH": "7.8",
    "MEDIUM": "5.0",
    "LOW": "2.5",
}


def to_sarif_report(report: RepoAuditReport | SkillAuditReport) -> dict[str, Any]:
    """Convert a `RepoAuditReport` or `SkillAuditReport` into a standard SARIF 2.1.0 JSON dict."""
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        lvl = _SEVERITY_TO_SARIF_LEVEL.get(f.severity, "warning")
        sec_sev = _SEVERITY_TO_CVSS_STR.get(f.severity, "5.0")
        if f.rule_id not in rules_by_id:
            rules_by_id[f.rule_id] = {
                "id": f.rule_id,
                "name": f.category,
                "shortDescription": {"text": f"[{f.category}] {f.reason[:140]}"},
                "defaultConfiguration": {"level": lvl},
                "properties": {
                    "tags": ["security", "supply-chain", "ai-agent", f.policy_ref.lower()],
                    "security-severity": sec_sev,
                    "precision": "high",
                },
            }

        uri = f.file.replace("\\", "/").lstrip("/") or "WORKSPACE"
        line_num = max(1, int(getattr(f, "line", 1) or 1))
        results.append(
            {
                "ruleId": f.rule_id,
                "level": lvl,
                "message": {
                    "text": f"{f.reason} (Evidence: {f.evidence[:200]})",
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri, "uriBaseId": "%SRCROOT%"},
                            "region": {"startLine": line_num},
                        }
                    }
                ],
                "properties": {
                    "risk_score": f.score,
                    "category": f.category,
                    "policy_ref": f.policy_ref,
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA_URL,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "VeriGuard",
                        "version": __version__,
                        "informationUri": "https://github.com/dddc913/veriguard-agent",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": results,
            }
        ],
    }
