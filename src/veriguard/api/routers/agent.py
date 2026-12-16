"""Routes for the Compliance Review Agent (LangGraph + Hybrid RAG + Knowledge Diff)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from veriguard.api.schemas import ChatRequest, RollbackRequest, SyncRequest
from veriguard.api.state import AppContext


def build_agent_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(dependencies=[Depends(ctx.require_admin)])

    @router.post("/api/v1/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        ag = ctx.ensure_compliance_kb_initialized()
        result = ag.invoke(query=req.query, thread_id=req.thread_id, role=req.role)
        ctx.get_tracer().record_run(result)
        return result.model_dump()

    @router.post("/api/v1/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        from veriguard.agent.graph import AgentRunResult

        ag = ctx.ensure_compliance_kb_initialized()
        tr = ctx.get_tracer()

        def event_generator() -> Iterator[str]:
            for evt in ag.stream_events(query=req.query, thread_id=req.thread_id, role=req.role):
                if evt.get("event") == "final":
                    res = AgentRunResult.model_validate(evt["data"])
                    tr.record_run(res)
                yield f"event: {evt['event']}\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @router.post("/api/v1/kb/sync")
    def kb_sync(req: SyncRequest) -> dict[str, Any]:
        ag = ctx.ensure_compliance_kb_initialized()
        target_dir = ctx.cfg.corpus_v1_dir if req.target == "v1" else ctx.cfg.corpus_v2_dir
        ver = req.version_label or ("v1.0" if req.target == "v1" else "v2.0")
        summary = ag.gateway.diff_mgr.sync_directory(target_dir, version=ver)
        return summary.model_dump()

    @router.post("/api/v1/kb/rollback")
    def kb_rollback(req: RollbackRequest) -> dict[str, Any]:
        ag = ctx.ensure_compliance_kb_initialized()
        try:
            summary = ag.gateway.diff_mgr.rollback(req.target_version)
            return summary.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/api/v1/kb/versions")
    def kb_versions() -> dict[str, Any]:
        ag = ctx.ensure_compliance_kb_initialized()
        return {
            "active_version": ag.gateway.diff_mgr.get_active_version(),
            "active_clauses": len(ag.gateway.diff_mgr.store.list_all()),
            "versions": ag.gateway.diff_mgr.list_versions(),
        }

    @router.get("/api/v1/audit/mcp")
    def mcp_audit_log() -> dict[str, Any]:
        ag = ctx.ensure_compliance_kb_initialized()
        return {
            "count": len(ag.gateway.policy.audit_log),
            "events": [e.model_dump() for e in ag.gateway.policy.audit_log[-50:]],
        }

    return router
