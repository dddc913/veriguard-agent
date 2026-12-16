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
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

import httpx

from veriguard.security.content_policy import WebhookTargetConfig
from veriguard.security.ssrf import (
    FORBIDDEN_SSRF_HOSTS,
    _is_forbidden_ssrf_host,
    _is_ipv6_translation_address,
    _unwrap_embedded_ipv4,
)

logger = logging.getLogger(__name__)


def _is_global_routable_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str.strip("[]"))
    if isinstance(ip, ipaddress.IPv6Address):
        if _is_ipv6_translation_address(ip):
            return False
        embedded = _unwrap_embedded_ipv4(ip)
        if embedded is not None:
            ip = embedded
    if str(ip) in FORBIDDEN_SSRF_HOSTS:
        return False
    return bool(ip.is_global) and not (ip.is_multicast or ip.is_unspecified)


def _is_webhook_url_allowed(url: str, *, allow_private_url: bool) -> bool:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if _is_forbidden_ssrf_host(host):
        return False
    if allow_private_url:
        return True
    try:
        if not _is_global_routable_ip(host):
            return False
    except ValueError:
        if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
            return False
        try:
            for info in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80)):
                addr = str(info[4][0])
                if not _is_global_routable_ip(addr):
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
        self._sync_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vg-webhook")
        self.deliveries_ok: int = 0
        self.deliveries_failed: int = 0

    async def aclose(self) -> None:
        pending = list(self._tasks)
        if pending:
            await asyncio.wait(pending, timeout=2.0)
        self._sync_pool.shutdown(wait=False)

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
                allowed = await asyncio.to_thread(
                    _is_webhook_url_allowed, tgt.url, allow_private_url=tgt.allow_private_url
                )
                if not allowed:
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
            self._sync_pool.submit(self._dispatch_sync, event_type, title, details)
