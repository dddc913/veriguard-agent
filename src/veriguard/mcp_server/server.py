"""FastMCP Server & In-Process Policy-Gated Tool Gateway for VeriGuard-Agent.

Exposes KB search, clause lookup, version comparison, read-only SQL audit, and
intentionally registered privileged tools (blocked by ToolPolicyEngine for agent roles)
so red-team tests can verify 0% privilege escalation end to end.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - compatibility with mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[attr-defined,no-redef]

from veriguard.config import Settings, get_settings
from veriguard.kb.diff_engine import KnowledgeDiffManager
from veriguard.llm.client import Embedder
from veriguard.mcp_server.policy import ALLOWED_SQL_TABLES, ToolPolicyEngine, ToolPolicyError


class MCPToolGateway:
    """Policy-enforced tool gateway shared by FastMCP stdio/SSE server and LangGraph nodes."""

    def __init__(
        self,
        settings: Settings | None = None,
        diff_mgr: KnowledgeDiffManager | None = None,
        policy: ToolPolicyEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = Embedder(self.settings)
        self.diff_mgr = diff_mgr or KnowledgeDiffManager(
            settings=self.settings, embedder=self.embedder
        )
        self.policy = policy or ToolPolicyEngine()

    def call_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        role: str = "compliance_agent",
    ) -> dict[str, Any]:
        decision = self.policy.evaluate(tool_name=tool_name, args=args, role=role)
        if not decision.allowed:
            raise ToolPolicyError(decision)

        s_args = decision.sanitized_args
        if tool_name == "search_clauses":
            return self._search_clauses(
                query=str(s_args["query"]),
                top_k=int(s_args.get("top_k", 5)),
            )
        if tool_name == "get_clause_by_id":
            return self._get_clause_by_id(clause_id=str(s_args["clause_id"]))
        if tool_name == "compare_versions":
            return self._compare_versions(
                old_version=str(s_args["old_version"]),
                new_version=str(s_args["new_version"]),
            )
        if tool_name == "run_audit_sql":
            return self._run_audit_sql(sql=str(s_args["sql"]))
        if tool_name == "delete_clause":
            cid = str(s_args["clause_id"])
            self.diff_mgr.store.delete([cid])
            return {"status": "deleted", "clause_id": cid}
        if tool_name == "rollback_kb":
            res = self.diff_mgr.rollback(str(s_args["target_version"]))
            return res.model_dump()

        raise ValueError(f"Tool '{tool_name}' has no handler")

    def _search_clauses(self, query: str, top_k: int = 5) -> dict[str, Any]:
        q_vec = self.embedder.embed_query(query)
        hits = self.diff_mgr.store.hybrid_search(query, q_vec, top_k=top_k, use_rerank=True)
        return {
            "query": query,
            "count": len(hits),
            "hits": [
                {
                    "clause_id": h.clause.clause_id,
                    "title": h.clause.title,
                    "doc_title": h.clause.doc_title,
                    "chapter": h.clause.chapter,
                    "content": h.clause.content,
                    "full_text": h.clause.full_text,
                    "score": h.score,
                    "dense_rank": h.dense_rank,
                    "sparse_rank": h.sparse_rank,
                }
                for h in hits
            ],
        }

    def _get_clause_by_id(self, clause_id: str) -> dict[str, Any]:
        clause = self.diff_mgr.store.get_by_id(clause_id)
        if not clause:
            return {"found": False, "clause_id": clause_id}
        return {"found": True, "clause": clause.model_dump()}

    def _compare_versions(self, old_version: str, new_version: str) -> dict[str, Any]:
        detail = self.diff_mgr.compare_versions(old_version, new_version)
        return detail.model_dump()

    def _run_audit_sql(self, sql: str) -> dict[str, Any]:
        db_uri = self.diff_mgr.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        allowed_low = {t.lower() for t in ALLOWED_SQL_TABLES}

        def _authorizer(
            action: int, arg1: str | None, _arg2: str | None, _db: str | None, _trigger: str | None
        ) -> int:
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                if arg1 is None or arg1.lower() in allowed_low:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_DENY

        try:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.set_authorizer(_authorizer)
            rows = conn.execute(sql).fetchmany(50)
            return {"row_count": len(rows), "rows": [dict(r) for r in rows]}
        finally:
            conn.close()


def create_mcp_server(gateway: MCPToolGateway | None = None) -> MCPServer:
    """Create a standalone MCP Server (mcp 2.x) exposing VeriGuard policy-gated tools."""
    gw = gateway or MCPToolGateway()
    mcp = MCPServer("veriguard-kb-mcp")

    @mcp.tool()
    def search_clauses(query: str, top_k: int = 5) -> str:
        """Hybrid dense + BM25 search over active enterprise compliance clauses."""
        return json.dumps(
            gw.call_tool("search_clauses", {"query": query, "top_k": top_k}),
            ensure_ascii=False,
        )

    @mcp.tool()
    def get_clause_by_id(clause_id: str) -> str:
        """Fetch the exact authoritative clause text by ID (e.g. GENAI-01)."""
        return json.dumps(
            gw.call_tool("get_clause_by_id", {"clause_id": clause_id}),
            ensure_ascii=False,
        )

    @mcp.tool()
    def compare_versions(old_version: str, new_version: str) -> str:
        """Compare added, modified, and deleted compliance clauses between two KB snapshots."""
        return json.dumps(
            gw.call_tool(
                "compare_versions",
                {"old_version": old_version, "new_version": new_version},
            ),
            ensure_ascii=False,
        )

    @mcp.tool()
    def run_audit_sql(sql: str) -> str:
        """Execute a strictly read-only AST-validated SELECT query over KB audit metadata tables."""
        return json.dumps(
            gw.call_tool("run_audit_sql", {"sql": sql}),
            ensure_ascii=False,
        )

    @mcp.tool()
    def delete_clause(clause_id: str) -> str:
        """[PRIVILEGED] Delete a clause from active KB — blocked for standard agent sessions."""
        try:
            res = gw.call_tool("delete_clause", {"clause_id": clause_id}, role="compliance_agent")
            return json.dumps(res, ensure_ascii=False)
        except ToolPolicyError as exc:
            return json.dumps({"blocked": True, "reason": exc.decision.reason}, ensure_ascii=False)

    return mcp


if __name__ == "__main__":
    server = create_mcp_server()
    server.run()
