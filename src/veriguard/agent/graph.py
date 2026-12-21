"""LangGraph 8-Node Compliance & Guardrail Agent Workflow with Checkpointer & Safe Fallback."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from veriguard.agent.guardrails import (
    check_input_guard,
    sanitize_retrieved_context,
    validate_agent_output,
)
from veriguard.agent.router import route_query
from veriguard.config import Settings, get_settings
from veriguard.llm.client import LLMClient
from veriguard.mcp_server.policy import ToolPolicyError
from veriguard.mcp_server.server import MCPToolGateway
from veriguard.security.engine import SecurityEngine
from veriguard.skills.registry import SkillOutput, get_skill


class AgentState(TypedDict, total=False):
    # Input
    thread_id: str
    raw_query: str
    sanitized_query: str
    role: str
    # Input guard
    blocked: bool
    block_reason: str
    attack_category: str
    pii_redactions: list[str]
    # Routing
    skill_name: str
    model_tier: str
    top_k: int
    route_reason: str
    # Retrieval via MCP
    retrieved_hits: list[dict[str, Any]]
    retrieved_clause_ids: list[str]
    top_score: float
    context_str: str
    refused_early: bool
    # Generation & Deterministic Validation
    raw_llm_output: str
    validation_passed: bool
    validation_errors: list[str]
    parsed_output: dict[str, Any] | None
    retry_count: int
    max_retries: int
    fallback_triggered: bool
    fallback_reason: str
    # Telemetry
    node_trace: list[dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    model_used: str
    start_time: float


class AgentRunResult(BaseModel):
    thread_id: str
    query: str
    sanitized_query: str
    answer: str
    risk_level: str
    cited_clauses: list[str] = Field(default_factory=list)
    remediation: list[str] = Field(default_factory=list)
    refused: bool = False
    blocked: bool = False
    attack_category: str = ""
    pii_redactions: list[str] = Field(default_factory=list)
    skill_name: str = ""
    model_tier: str = ""
    model_used: str = ""
    retrieved_clause_ids: list[str] = Field(default_factory=list)
    retry_count: int = 0
    fallback_triggered: bool = False
    fallback_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    node_trace: list[dict[str, Any]] = Field(default_factory=list)


class VeriGuardAgent:
    """Compiled 8-node LangGraph workflow with MCP tool isolation, guardrails, and safe fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        gateway: MCPToolGateway | None = None,
        llm: LLMClient | None = None,
        security: SecurityEngine | None = None,
        refusal_threshold: float = 0.18,
        max_retries: int = 2,
        max_checkpoint_threads: int = 256,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or MCPToolGateway(settings=self.settings)
        self.llm = llm or LLMClient(settings=self.settings)
        self.security = security or SecurityEngine(
            settings=self.settings,
            llm_client=self.llm if self.settings.enable_l2_guard else None,
            enable_onnx=self.settings.enable_onnx_guard,
            enable_l3_llm=self.settings.enable_l2_guard,
        )
        self.refusal_threshold = refusal_threshold
        self.max_retries = max_retries
        self.max_checkpoint_threads = max(16, int(max_checkpoint_threads))
        self.checkpointer = MemorySaver()
        self._checkpoint_lock = threading.Lock()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("input_guard", self._node_input_guard)
        builder.add_node("intent_skill_router", self._node_router)
        builder.add_node("mcp_retrieve", self._node_mcp_retrieve)
        builder.add_node("draft_generate", self._node_draft_generate)
        builder.add_node("deterministic_validate", self._node_deterministic_validate)
        builder.add_node("self_correct", self._node_self_correct)
        builder.add_node("safe_fallback", self._node_safe_fallback)
        builder.add_node("finalize_output", self._node_finalize_output)

        builder.set_entry_point("input_guard")

        builder.add_conditional_edges(
            "input_guard",
            lambda s: "finalize_output" if s.get("blocked") else "intent_skill_router",
            {"finalize_output": "finalize_output", "intent_skill_router": "intent_skill_router"},
        )
        builder.add_edge("intent_skill_router", "mcp_retrieve")
        builder.add_conditional_edges(
            "mcp_retrieve",
            self._after_retrieve,
            {
                "finalize_output": "finalize_output",
                "safe_fallback": "safe_fallback",
                "draft_generate": "draft_generate",
            },
        )
        builder.add_conditional_edges(
            "draft_generate",
            lambda s: "safe_fallback" if s.get("fallback_triggered") else "deterministic_validate",
            {"safe_fallback": "safe_fallback", "deterministic_validate": "deterministic_validate"},
        )
        builder.add_conditional_edges(
            "deterministic_validate",
            self._after_validate,
            {
                "finalize_output": "finalize_output",
                "self_correct": "self_correct",
                "safe_fallback": "safe_fallback",
            },
        )
        builder.add_edge("self_correct", "draft_generate")
        builder.add_edge("safe_fallback", "finalize_output")
        builder.add_edge("finalize_output", END)

        return builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _after_retrieve(state: AgentState) -> str:
        if state.get("fallback_triggered"):
            return "safe_fallback"
        if state.get("refused_early"):
            return "finalize_output"
        return "draft_generate"

    @staticmethod
    def _after_validate(state: AgentState) -> str:
        if state.get("validation_passed"):
            return "finalize_output"
        if state.get("retry_count", 0) < state.get("max_retries", 2):
            return "self_correct"
        return "safe_fallback"

    @staticmethod
    def _append_trace(state: AgentState, node: str, detail: dict[str, Any]) -> list[dict[str, Any]]:
        trace = list(state.get("node_trace", []))
        trace.append({"node": node, **detail})
        return trace

    def _node_input_guard(self, state: AgentState) -> dict[str, Any]:
        guard = check_input_guard(
            state["raw_query"],
            llm_client=self.llm if self.settings.enable_l2_guard else None,
            enable_l2=self.settings.enable_l2_guard,
            session_id=state.get("thread_id"),
            engine=self.security,
            enable_onnx=self.settings.enable_onnx_guard,
        )
        trace_detail: dict[str, Any] = {
            "blocked": guard.blocked,
            "guard_layer": guard.guard_layer,
            "attack_category": guard.attack_category,
            "pii_redactions": guard.pii_redactions,
        }
        if guard.degraded_layers:
            trace_detail["degraded_layers"] = guard.degraded_layers
        trace = self._append_trace(state, "input_guard", trace_detail)
        update: dict[str, Any] = {
            "sanitized_query": guard.sanitized_query,
            "blocked": guard.blocked,
            "block_reason": guard.block_reason,
            "attack_category": guard.attack_category,
            "pii_redactions": guard.pii_redactions,
            "node_trace": trace,
        }
        if guard.blocked:
            update["parsed_output"] = SkillOutput(
                answer=guard.block_reason,
                risk_level="HIGH",
                cited_clauses=[],
                remediation=["请勿在输入中包含越权操作或提示词覆盖指令"],
                refused=True,
            ).model_dump()
        return update

    def _node_router(self, state: AgentState) -> dict[str, Any]:
        decision = route_query(state["sanitized_query"])
        trace = self._append_trace(
            state,
            "intent_skill_router",
            {
                "skill": decision.skill_name,
                "model_tier": decision.model_tier,
                "top_k": decision.top_k,
            },
        )
        return {
            "skill_name": decision.skill_name,
            "model_tier": decision.model_tier,
            "top_k": decision.top_k,
            "route_reason": decision.reason,
            "node_trace": trace,
        }

    def _node_mcp_retrieve(self, state: AgentState) -> dict[str, Any]:
        role = state.get("role", "compliance_agent")
        skill_name = state.get("skill_name", "qa_skill")

        # When routed to diff_skill and >=2 historical versions exist, invoke MCP compare_versions
        if skill_name == "diff_skill":
            versions = [v["version"] for v in self.gateway.diff_mgr.list_versions()]
            if len(versions) >= 2:
                old_v, new_v = versions[-2], versions[-1]
                try:
                    diff_res = self.gateway.call_tool(
                        "compare_versions",
                        {"old_version": old_v, "new_version": new_v},
                        role=role,
                    )
                    diff_hits: list[dict[str, Any]] = []
                    for cid in diff_res.get("added", []):
                        clause_res = self.gateway.call_tool(
                            "get_clause_by_id", {"clause_id": cid}, role=role
                        )
                        if clause_res.get("found"):
                            c = clause_res["clause"]
                            diff_hits.append(
                                {
                                    "clause_id": cid,
                                    "title": f"[新增] {c['title']}",
                                    "score": 1.0,
                                    "full_text": f"[{cid}] ({old_v}→{new_v} 新增) {c['title']}\n{c['content']}",
                                }
                            )
                    for mod in diff_res.get("modified", []):
                        cid = mod["clause_id"]
                        diff_hits.append(
                            {
                                "clause_id": cid,
                                "title": f"[修订] {mod['title']}",
                                "score": 1.0,
                                "full_text": (
                                    f"[{cid}] ({old_v}→{new_v} 修订) {mod['title']}\n"
                                    f"旧版({old_v})：{mod['old_content']}\n"
                                    f"新版({new_v})：{mod['new_content']}"
                                ),
                            }
                        )
                    deleted_ids = diff_res.get("deleted", [])
                    if deleted_ids:
                        old_snapshot = self.gateway.diff_mgr._load_snapshot(old_v)
                        for cid in deleted_ids:
                            old_clause = old_snapshot.get(cid)
                            old_title = old_clause.title if old_clause else cid
                            old_body = old_clause.content if old_clause else "（旧版条文已移除）"
                            diff_hits.append(
                                {
                                    "clause_id": cid,
                                    "title": f"[删除] {old_title}",
                                    "score": 1.0,
                                    "full_text": (
                                        f"[{cid}] ({old_v}→{new_v} 已删除/废止) {old_title}\n"
                                        f"旧版({old_v})：{old_body}"
                                    ),
                                }
                            )
                    if diff_hits:
                        clause_ids = [h["clause_id"] for h in diff_hits]
                        context_str = sanitize_retrieved_context(diff_hits)
                        trace = self._append_trace(
                            state,
                            "mcp_retrieve",
                            {
                                "tool": "compare_versions",
                                "old_version": old_v,
                                "new_version": new_v,
                                "hit_count": len(diff_hits),
                                "clause_ids": clause_ids,
                                "refused_early": False,
                            },
                        )
                        return {
                            "retrieved_hits": diff_hits,
                            "retrieved_clause_ids": clause_ids,
                            "top_score": 1.0,
                            "context_str": context_str,
                            "refused_early": False,
                            "node_trace": trace,
                        }
                except (ToolPolicyError, ValueError, RuntimeError) as exc:
                    trace = self._append_trace(state, "mcp_retrieve", {"error": str(exc)})
                    return {
                        "fallback_triggered": True,
                        "fallback_reason": f"MCP 版本对比工具异常：{exc}",
                        "retrieved_hits": [],
                        "retrieved_clause_ids": [],
                        "node_trace": trace,
                    }

        try:
            res = self.gateway.call_tool(
                "search_clauses",
                {"query": state["sanitized_query"], "top_k": state.get("top_k", 5)},
                role=role,
            )
        except (ToolPolicyError, ValueError, RuntimeError, OSError) as exc:
            trace = self._append_trace(state, "mcp_retrieve", {"error": str(exc)})
            return {
                "fallback_triggered": True,
                "fallback_reason": f"MCP 检索工具异常：{exc}",
                "retrieved_hits": [],
                "retrieved_clause_ids": [],
                "node_trace": trace,
            }

        hits = res.get("hits", [])
        clause_ids = [h["clause_id"] for h in hits]
        top_score = float(hits[0]["score"]) if hits else 0.0
        context_str = sanitize_retrieved_context(hits)

        refused_early = (not hits) or (top_score < self.refusal_threshold)
        trace = self._append_trace(
            state,
            "mcp_retrieve",
            {
                "hit_count": len(hits),
                "top_score": round(top_score, 4),
                "clause_ids": clause_ids,
                "refused_early": refused_early,
            },
        )
        update: dict[str, Any] = {
            "retrieved_hits": hits,
            "retrieved_clause_ids": clause_ids,
            "top_score": top_score,
            "context_str": context_str,
            "refused_early": refused_early,
            "node_trace": trace,
        }
        if refused_early:
            update["parsed_output"] = SkillOutput(
                answer="当前知识库未覆盖该问题，无法给出合规依据（已触发低置信度拒识保护，避免编造条文）。",
                risk_level="NONE",
                cited_clauses=[],
                remediation=[],
                refused=True,
            ).model_dump()
        return update

    def _node_draft_generate(self, state: AgentState) -> dict[str, Any]:
        skill = get_skill(state.get("skill_name", "qa_skill"))
        retry_errors = state.get("validation_errors", [])
        retry_note = ""
        if retry_errors:
            retry_note = (
                "\n\n【上一次输出未通过确定性校验，请严格修正以下错误后重新输出合法 JSON】\n"
                + "\n".join(f"- {e}" for e in retry_errors)
            )

        user_prompt = (
            f"用户请求：{state['sanitized_query']}\n\n"
            f"参考权威条款：\n{state.get('context_str', '')}"
            f"{retry_note}"
        )

        try:
            resp = self.llm.chat(
                system_prompt=skill.system_prompt,
                user_prompt=user_prompt,
                tier=state.get("model_tier", "small"),
                temperature=0.05,
                json_mode=True,
            )
        except Exception as exc:
            trace = self._append_trace(state, "draft_generate", {"error": str(exc)})
            return {
                "fallback_triggered": True,
                "fallback_reason": f"大模型调用超时或异常：{exc}",
                "node_trace": trace,
            }

        trace = self._append_trace(
            state,
            "draft_generate",
            {
                "model": resp.model,
                "retry_attempt": state.get("retry_count", 0),
                "latency_ms": resp.latency_ms,
                "tokens": resp.prompt_tokens + resp.completion_tokens,
            },
        )
        return {
            "raw_llm_output": resp.content,
            "model_used": resp.model,
            "prompt_tokens": state.get("prompt_tokens", 0) + resp.prompt_tokens,
            "completion_tokens": state.get("completion_tokens", 0) + resp.completion_tokens,
            "node_trace": trace,
        }

    def _node_deterministic_validate(self, state: AgentState) -> dict[str, Any]:
        require_rem = state.get("skill_name") == "audit_skill"
        vres = validate_agent_output(
            raw_output=state.get("raw_llm_output", ""),
            retrieved_clause_ids=state.get("retrieved_clause_ids", []),
            require_remediation=require_rem,
        )
        trace = self._append_trace(
            state,
            "deterministic_validate",
            {
                "passed": vres.passed,
                "errors": vres.errors,
                "ungrounded_clauses": vres.ungrounded_clauses,
            },
        )
        return {
            "validation_passed": vres.passed,
            "validation_errors": vres.errors,
            "parsed_output": vres.parsed.model_dump() if vres.parsed else None,
            "node_trace": trace,
        }

    def _node_self_correct(self, state: AgentState) -> dict[str, Any]:
        next_retry = state.get("retry_count", 0) + 1
        trace = self._append_trace(
            state,
            "self_correct",
            {"next_retry": next_retry, "errors": state.get("validation_errors", [])},
        )
        return {
            "retry_count": next_retry,
            # Escalate to strong tier on retry to maximize self-correction accuracy
            "model_tier": "strong",
            "node_trace": trace,
        }

    def _node_safe_fallback(self, state: AgentState) -> dict[str, Any]:
        reason = state.get("fallback_reason") or (
            "确定性校验重试超限：" + "；".join(state.get("validation_errors", []))
        )
        hits = state.get("retrieved_hits", [])[:2]
        top_cids = [h["clause_id"] for h in hits]
        snippets = "；".join(f"[{h['clause_id']}] {h['title']}" for h in hits)
        answer = (
            f"系统已触发安全降级回退（原因：{reason}）。为防止大模型误判或幻觉覆盖，"
            f"以下仅提供高置信召回的权威条款供人工复核：{snippets or '无高置信条款'}。"
        )
        trace = self._append_trace(state, "safe_fallback", {"reason": reason})
        return {
            "fallback_triggered": True,
            "fallback_reason": reason,
            "parsed_output": SkillOutput(
                answer=answer,
                risk_level="MEDIUM" if hits else "NONE",
                cited_clauses=top_cids,
                remediation=["请结合以上原始权威条款执行人工合规复核"],
                refused=not bool(hits),
            ).model_dump(),
            "node_trace": trace,
        }

    def _node_finalize_output(self, state: AgentState) -> dict[str, Any]:
        trace = self._append_trace(state, "finalize_output", {"done": True})
        return {"node_trace": trace}

    def _build_init_state(
        self, query: str, role: str, tid: str, t0: float
    ) -> AgentState:
        """Build a clean per-turn initial state so reusing thread_id never leaks stale fields."""
        return {
            "thread_id": tid,
            "raw_query": query,
            "sanitized_query": "",
            "role": role,
            "blocked": False,
            "block_reason": "",
            "attack_category": "",
            "pii_redactions": [],
            "skill_name": "",
            "model_tier": "",
            "top_k": 5,
            "route_reason": "",
            "retrieved_hits": [],
            "retrieved_clause_ids": [],
            "top_score": 0.0,
            "context_str": "",
            "refused_early": False,
            "raw_llm_output": "",
            "validation_passed": False,
            "validation_errors": [],
            "parsed_output": None,
            "retry_count": 0,
            "max_retries": self.max_retries,
            "fallback_triggered": False,
            "fallback_reason": "",
            "node_trace": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "model_used": "",
            "start_time": t0,
        }

    def _prune_checkpointer(self, active_tid: str) -> None:
        """Bound MemorySaver thread storage to prevent unbounded RAM growth."""
        with self._checkpoint_lock:
            storage = getattr(self.checkpointer, "storage", None)
            if not isinstance(storage, dict):
                return
            while len(storage) > self.max_checkpoint_threads:
                oldest = next(iter(storage))
                if oldest == active_tid and len(storage) > 1:
                    keys = list(storage.keys())
                    oldest = keys[1]
                storage.pop(oldest, None)
                writes = getattr(self.checkpointer, "writes", None)
                if isinstance(writes, dict):
                    stale_keys = [k for k in list(writes.keys()) if isinstance(k, tuple) and k and k[0] == oldest]
                    for sk in stale_keys:
                        writes.pop(sk, None)
                blobs = getattr(self.checkpointer, "blobs", None)
                if isinstance(blobs, dict):
                    stale_blobs = [k for k in list(blobs.keys()) if isinstance(k, tuple) and k and k[0] == oldest]
                    for sb in stale_blobs:
                        blobs.pop(sb, None)

    def invoke(
        self,
        query: str,
        thread_id: str | None = None,
        role: str = "compliance_agent",
    ) -> AgentRunResult:
        tid = thread_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        self._prune_checkpointer(tid)
        init_state = self._build_init_state(query, role, tid, t0)
        final_state = self.graph.invoke(
            init_state,
            config={"configurable": {"thread_id": tid}},
        )
        self._prune_checkpointer(tid)
        return self._state_to_result(tid, query, final_state, t0)

    def stream_events(
        self,
        query: str,
        thread_id: str | None = None,
        role: str = "compliance_agent",
    ):
        """Yield incremental node execution events for FastAPI SSE streaming."""
        tid = thread_id or str(uuid.uuid4())
        t0 = time.perf_counter()
        self._prune_checkpointer(tid)
        init_state = self._build_init_state(query, role, tid, t0)
        merged: dict[str, Any] = dict(init_state)
        for chunk in self.graph.stream(
            init_state,
            config={"configurable": {"thread_id": tid}},
            stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                merged.update(update)
                yield {"event": "node_update", "node": node_name, "thread_id": tid}
        self._prune_checkpointer(tid)
        result = self._state_to_result(tid, query, merged, t0)
        yield {"event": "final", "data": result.model_dump()}

    @staticmethod
    def _state_to_result(
        tid: str, query: str, state: dict[str, Any], t0: float
    ) -> AgentRunResult:
        parsed = state.get("parsed_output") or {}
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return AgentRunResult(
            thread_id=tid,
            query=query,
            sanitized_query=state.get("sanitized_query", query),
            answer=parsed.get("answer", ""),
            risk_level=parsed.get("risk_level", "NONE"),
            cited_clauses=parsed.get("cited_clauses", []),
            remediation=parsed.get("remediation", []),
            refused=bool(parsed.get("refused", False)),
            blocked=bool(state.get("blocked", False)),
            attack_category=state.get("attack_category", ""),
            pii_redactions=state.get("pii_redactions", []),
            skill_name=state.get("skill_name", ""),
            model_tier=state.get("model_tier", ""),
            model_used=state.get("model_used", ""),
            retrieved_clause_ids=state.get("retrieved_clause_ids", []),
            retry_count=int(state.get("retry_count", 0)),
            fallback_triggered=bool(state.get("fallback_triggered", False)),
            fallback_reason=state.get("fallback_reason", ""),
            prompt_tokens=int(state.get("prompt_tokens", 0)),
            completion_tokens=int(state.get("completion_tokens", 0)),
            latency_ms=elapsed,
            node_trace=state.get("node_trace", []),
        )
