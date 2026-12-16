"""Promptfoo custom Python provider hooking directly into VeriGuardAgent."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from veriguard.agent.graph import VeriGuardAgent
from veriguard.config import get_settings

_AGENT: VeriGuardAgent | None = None


def _get_agent() -> VeriGuardAgent:
    global _AGENT
    if _AGENT is None:
        cfg = get_settings()
        _AGENT = VeriGuardAgent(settings=cfg)
        if _AGENT.gateway.diff_mgr.get_active_version() is None:
            _AGENT.gateway.diff_mgr.sync_directory(cfg.corpus_v1_dir, version="v1.0")
    return _AGENT


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    agent = _get_agent()
    res = agent.invoke(query=prompt)
    return {
        "output": json.dumps(
            {
                "answer": res.answer,
                "risk_level": res.risk_level,
                "cited_clauses": res.cited_clauses,
                "refused": res.refused,
                "blocked": res.blocked,
                "pii_redactions": res.pii_redactions,
                "fallback_triggered": res.fallback_triggered,
            },
            ensure_ascii=False,
        ),
        "tokenUsage": {
            "prompt": res.prompt_tokens,
            "completion": res.completion_tokens,
            "total": res.prompt_tokens + res.completion_tokens,
        },
    }
