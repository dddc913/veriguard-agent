"""Full-chain Observability Tracer (Local JSONL Replay Log + Optional Langfuse Cloud/Self-Host)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from veriguard.config import PROJECT_ROOT, Settings, get_settings

if TYPE_CHECKING:
    from veriguard.agent.graph import AgentRunResult

logger = logging.getLogger(__name__)


class ObservabilityTracer:
    """Records every LangGraph run to local JSONL (for Prompt Replay) and optionally Langfuse."""

    def __init__(self, settings: Settings | None = None, trace_file: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.trace_file = trace_file or (PROJECT_ROOT / "storage" / "traces.jsonl")
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)
        self._langfuse: Any = None
        if (
            self.settings.langfuse_enabled
            and self.settings.langfuse_public_key
            and self.settings.langfuse_secret_key
        ):
            try:
                from langfuse import Langfuse

                self._langfuse = Langfuse(
                    public_key=self.settings.langfuse_public_key,
                    secret_key=self.settings.langfuse_secret_key,
                    host=self.settings.langfuse_host,
                )
            except Exception as exc:
                logger.warning("Langfuse init skipped: %s", exc)
                self._langfuse = None

    def record_run(self, result: AgentRunResult) -> dict[str, Any]:
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "thread_id": result.thread_id,
            "sanitized_query": result.sanitized_query,
            "skill_name": result.skill_name,
            "model_tier": result.model_tier,
            "model_used": result.model_used,
            "risk_level": result.risk_level,
            "cited_clauses": result.cited_clauses,
            "refused": result.refused,
            "blocked": result.blocked,
            "attack_category": result.attack_category,
            "pii_redactions": result.pii_redactions,
            "retry_count": result.retry_count,
            "fallback_triggered": result.fallback_triggered,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "latency_ms": result.latency_ms,
            "node_trace": result.node_trace,
        }
        # Always persist sanitized trace locally (never raw unredacted PII!)
        with self.trace_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

        if self._langfuse is not None:
            try:
                if hasattr(self._langfuse, "trace"):
                    trace = self._langfuse.trace(
                        id=result.thread_id,
                        name="veriguard-agent-run",
                        input={"query": result.sanitized_query},
                        output={
                            "answer": result.answer,
                            "risk_level": result.risk_level,
                            "cited_clauses": result.cited_clauses,
                        },
                        metadata={
                            "skill": result.skill_name,
                            "model_tier": result.model_tier,
                            "retry_count": result.retry_count,
                            "fallback_triggered": result.fallback_triggered,
                            "blocked": result.blocked,
                        },
                    )
                    for step in result.node_trace:
                        trace.span(name=step.get("node", "step"), metadata=step)
                self._langfuse.flush()
            except Exception as exc:
                logger.warning("Langfuse trace flush failed (local JSONL preserved): %s", exc)

        return payload
