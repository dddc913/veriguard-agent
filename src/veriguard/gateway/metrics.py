"""Zero-dependency Prometheus 0.0.4 exposition renderer for VeriGuard gateway metrics."""

from __future__ import annotations

from collections import Counter

from veriguard.gateway.key_store import RelayKeyStore
from veriguard.observability.audit_store import PersistentAuditStore
from veriguard.observability.webhooks import WebhookDispatcher


def render_prometheus_metrics(
    *,
    req_counters: Counter[tuple[str, str, str]],
    strikes_total: int,
    key_store: RelayKeyStore,
    audit_store: PersistentAuditStore,
    webhooks: WebhookDispatcher,
    hitl_pending: int = 0,
) -> str:
    """Render Prometheus 0.0.4 exposition text metrics without external dependencies."""
    lines: list[str] = [
        "# HELP veriguard_relay_requests_total Total relay gateway requests by lane, mode, and endpoint.",
        "# TYPE veriguard_relay_requests_total counter",
    ]
    for (lane, mode, ep), count in sorted(req_counters.items()):
        lines.append(
            f'veriguard_relay_requests_total{{lane="{lane}",mode="{mode}",endpoint="{ep}"}} {count}'
        )
    lines.extend(
        [
            "# HELP veriguard_relay_strikes_total Total high-confidence strikes recorded.",
            "# TYPE veriguard_relay_strikes_total counter",
            f"veriguard_relay_strikes_total {strikes_total}",
            "# HELP veriguard_relay_keys_by_status Current virtual keys grouped by status.",
            "# TYPE veriguard_relay_keys_by_status gauge",
        ]
    )
    key_summary = key_store.get_stats().get("keys", {})
    for st in ("active", "quarantined", "banned"):
        lines.append(f'veriguard_relay_keys_by_status{{status="{st}"}} {int(key_summary.get(st, 0))}')
    audit_sum = audit_store.get_stats()
    eff_hitl_pending = hitl_pending if hitl_pending else int(audit_sum.get("pending_hitl", 0))
    lines.extend(
        [
            "# HELP veriguard_audit_events_total Persistent security audit events by decision.",
            "# TYPE veriguard_audit_events_total counter",
            f'veriguard_audit_events_total{{decision="total"}} {int(audit_sum.get("total_events", 0))}',
            f'veriguard_audit_events_total{{decision="blocked"}} {int(audit_sum.get("blocked_events", 0))}',
            "# HELP veriguard_hitl_pending Pending HITL approval requests.",
            "# TYPE veriguard_hitl_pending gauge",
            f"veriguard_hitl_pending {eff_hitl_pending}",
            "# HELP veriguard_webhook_deliveries_total Alert webhook delivery counts.",
            "# TYPE veriguard_webhook_deliveries_total counter",
            f'veriguard_webhook_deliveries_total{{status="ok"}} {webhooks.deliveries_ok}',
            f'veriguard_webhook_deliveries_total{{status="failed"}} {webhooks.deliveries_failed}',
        ]
    )
    return "\n".join(lines) + "\n"
