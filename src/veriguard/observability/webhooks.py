"""Async Operational Alert Webhook Dispatcher (Generic JSON, Slack, Feishu/Lark, DingTalk).

Dispatches non-blocking notifications on critical gateway & MCP firewall events:
  - key_quarantined / key_banned
  - relay_block (opt-in)
  - mcp_rug_pull / mcp_tool_poisoned
  - hitl_pending
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import threading
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from veriguard.security.content_policy import WebhookTargetConfig, _is_forbidden_ssrf_host

logger = logging.getLogger(__name__)


def _is_webhook_url_allowed(url: str, *, allow_private_url: bool) -> bool:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if _is_forbidden_ssrf_host(host):
        return False
    if allow_private_url:
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
            return False
        try:
            for info in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80)):
                addr = info[4][0]
                ip = ipaddress.ip_address(addr)
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                    return False
        except OSError:
            return False
    return True


def format_webhook_payload(
    fmt: str,
    event_type: str,
    title: str,
    details: dict[str, Any],
) -> dict[str, Any]:
    """Format an operational alert payload for Generic JSON, Slack, Feishu/Lark, or DingTalk."""
    ts = datetime.now(UTC).isoformat()
    detail_lines = [f"- {k}: {v}" for k, v in details.items() if v not in ("", None, [], {})]
    summary_text = f"[VeriGuard Alert] {title}\nEvent: {event_type}\nTime: {ts}"
    if detail_lines:
        summary_text += "\n" + "\n".join(detail_lines[:10])

    if fmt == "slack":
        return {"text": summary_text}
    if fmt == "feishu":
        return {"msg_type": "text", "content": {"text": summary_text}}
    if fmt == "dingtalk":
        return {"msgtype": "text", "text": {"content": summary_text}}
    return {
        "source": "veriguard",
        "event": event_type,
        "title": title,
        "timestamp": ts,
        "details": details,
    }


class WebhookDispatcher:
    """Non-blocking, SSRF-checked operational alert dispatcher."""

    def __init__(self, targets: list[WebhookTargetConfig] | None = None) -> None:
        self._targets: list[WebhookTargetConfig] = list(targets or [])
        self._tasks: set[asyncio.Task[Any]] = set()
        self._lock = threading.Lock()
        self.deliveries_ok: int = 0
        self.deliveries_failed: int = 0

    def update_targets(self, targets: list[WebhookTargetConfig]) -> None:
        with self._lock:
            self._targets = list(targets)

    def _matching_targets(self, event_type: str) -> list[WebhookTargetConfig]:
        with self._lock:
            targets = list(self._targets)
        return [t for t in targets if "*" in t.events or event_type in t.events]

    async def dispatch_now(
        self,
        event_type: str,
        title: str,
        details: dict[str, Any],
    ) -> int:
        """Send matching webhooks asynchronously and return number of successful deliveries."""
        targets = self._matching_targets(event_type)
        if not targets:
            return 0
        sent = 0
        async with httpx.AsyncClient(follow_redirects=False) as client:
            for tgt in targets:
                if not _is_webhook_url_allowed(tgt.url, allow_private_url=tgt.allow_private_url):
                    logger.warning("Skipped disallowed webhook URL (SSRF policy): %s", tgt.url)
                    with self._lock:
                        self.deliveries_failed += 1
                    continue
                payload = format_webhook_payload(tgt.format, event_type, title, details)
                try:
                    resp = await client.post(
                        tgt.url,
                        json=payload,
                        timeout=tgt.timeout_seconds,
                    )
                    if 200 <= resp.status_code < 300:
                        sent += 1
                        with self._lock:
                            self.deliveries_ok += 1
                    else:
                        logger.warning(
                            "Webhook %s returned HTTP %s for event %s",
                            tgt.url,
                            resp.status_code,
                            event_type,
                        )
                        with self._lock:
                            self.deliveries_failed += 1
                except Exception as exc:
                    logger.warning("Webhook delivery failed for %s: %s", tgt.url, exc)
                    with self._lock:
                        self.deliveries_failed += 1
        return sent

    def _dispatch_sync(self, event_type: str, title: str, details: dict[str, Any]) -> None:
        targets = self._matching_targets(event_type)
        if not targets:
            return
        with httpx.Client(follow_redirects=False) as client:
            for tgt in targets:
                if not _is_webhook_url_allowed(tgt.url, allow_private_url=tgt.allow_private_url):
                    with self._lock:
                        self.deliveries_failed += 1
                    continue
                payload = format_webhook_payload(tgt.format, event_type, title, details)
                try:
                    resp = client.post(tgt.url, json=payload, timeout=tgt.timeout_seconds)
                    if 200 <= resp.status_code < 300:
                        with self._lock:
                            self.deliveries_ok += 1
                    else:
                        with self._lock:
                            self.deliveries_failed += 1
                except Exception:
                    with self._lock:
                        self.deliveries_failed += 1

    def emit(self, event_type: str, title: str, details: dict[str, Any]) -> None:
        """Fire-and-forget alert delivery safe to call from async or sync code."""
        if not self._matching_targets(event_type):
            return
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self.dispatch_now(event_type, title, details))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        except RuntimeError:
            t = threading.Thread(
                target=self._dispatch_sync,
                args=(event_type, title, details),
                daemon=True,
            )
            t.start()
