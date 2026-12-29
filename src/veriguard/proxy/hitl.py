"""Human-in-the-Loop (HITL) Approval Broker supporting both In-Process Events and Cross-Process SQLite Polling."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from pydantic import BaseModel

from veriguard.observability.audit_store import PersistentAuditStore
from veriguard.observability.webhooks import WebhookDispatcher

logger = logging.getLogger(__name__)


class ApprovalDecision(BaseModel):
    approval_id: str
    approved: bool
    status: str  # approved | rejected | timed_out
    reviewer_note: str = ""


class HITLApprovalBroker:
    """Pauses high-risk MCP tool calls until a human approves or rejects via Dashboard API or CLI."""

    def __init__(
        self,
        audit_store: PersistentAuditStore,
        timeout_seconds: float = 60.0,
        poll_interval_seconds: float = 0.25,
        webhooks: WebhookDispatcher | None = None,
    ) -> None:
        self.audit_store = audit_store
        self.timeout_seconds = timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.webhooks = webhooks
        self._waiters: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}

    def submit_request(
        self,
        *,
        session_id: str,
        role: str,
        tool_name: str,
        sanitized_args: dict[str, Any],
        reason: str,
        policy_refs: list[str],
    ) -> str:
        approval_id = self.audit_store.create_approval(
            session_id=session_id,
            role=role,
            tool_name=tool_name,
            sanitized_args=sanitized_args,
            reason=reason,
            policy_refs=policy_refs,
        )
        if self.webhooks is not None:
            self.webhooks.emit(
                "hitl_pending",
                f"MCP tool '{tool_name}' awaiting human approval ({approval_id})",
                {
                    "approval_id": approval_id,
                    "tool_name": tool_name,
                    "role": role,
                    "session_id": session_id,
                    "reason": reason[:180],
                },
            )
        return approval_id

    def decide(self, approval_id: str, *, approve: bool, reviewer_note: str = "") -> bool:
        status = "approved" if approve else "rejected"
        ok = self.audit_store.resolve_approval(approval_id, status=status, reviewer_note=reviewer_note)
        waiter = self._waiters.get(approval_id)
        if waiter is not None:
            loop, evt = waiter
            try:
                loop.call_soon_threadsafe(evt.set)
            except RuntimeError as exc:
                logger.debug("HITL waiter event loop already closed for %s: %s", approval_id, exc)
        return ok

    async def request_and_wait(
        self,
        *,
        session_id: str,
        role: str,
        tool_name: str,
        sanitized_args: dict[str, Any],
        reason: str,
        policy_refs: list[str],
        timeout_seconds: float | None = None,
    ) -> ApprovalDecision:
        # Check 5-minute approval cache first so post-timeout IDE retries execute immediately once approved!
        cached_apr = await asyncio.to_thread(
            self.audit_store.find_recent_approved_hitl,
            role=role,
            tool_name=tool_name,
            sanitized_args=sanitized_args,
        )
        if cached_apr is not None:
            return ApprovalDecision(
                approval_id=str(cached_apr["approval_id"]),
                approved=True,
                status="approved",
                reviewer_note=str(cached_apr.get("reviewer_note") or "cached_approval"),
            )

        approval_id = await asyncio.to_thread(
            self.submit_request,
            session_id=session_id,
            role=role,
            tool_name=tool_name,
            sanitized_args=sanitized_args,
            reason=reason,
            policy_refs=policy_refs,
        )
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + timeout
        evt = asyncio.Event()
        self._waiters[approval_id] = (asyncio.get_running_loop(), evt)

        try:
            while time.monotonic() < deadline:
                rec = await asyncio.to_thread(self.audit_store.get_approval, approval_id)
                if rec and rec["status"] in ("approved", "rejected"):
                    return ApprovalDecision(
                        approval_id=approval_id,
                        approved=(rec["status"] == "approved"),
                        status=rec["status"],
                        reviewer_note=rec.get("reviewer_note", ""),
                    )
                remaining = max(0.01, min(self.poll_interval_seconds, deadline - time.monotonic()))
                try:
                    await asyncio.wait_for(evt.wait(), timeout=remaining)
                except TimeoutError:
                    continue

            # Fail-closed on timeout — unless a reviewer committed a decision right at the deadline!
            timed_out = await asyncio.to_thread(
                self.audit_store.resolve_approval,
                approval_id,
                status="timed_out",
                reviewer_note="HITL approval timed out (fail-closed)",
            )
            if not timed_out:
                rec = await asyncio.to_thread(self.audit_store.get_approval, approval_id)
                if rec and rec["status"] in ("approved", "rejected"):
                    return ApprovalDecision(
                        approval_id=approval_id,
                        approved=(rec["status"] == "approved"),
                        status=rec["status"],
                        reviewer_note=rec.get("reviewer_note", ""),
                    )
            return ApprovalDecision(
                approval_id=approval_id,
                approved=False,
                status="timed_out",
                reviewer_note=f"HITL 审批超时（单号 {approval_id}，可执行 `veriguard hitl approve {approval_id}` 后重试）",
            )
        except asyncio.CancelledError:
            await asyncio.to_thread(
                self.audit_store.resolve_approval,
                approval_id,
                status="cancelled",
                reviewer_note="MCP client disconnected/cancelled",
            )
            raise
        finally:
            self._waiters.pop(approval_id, None)
