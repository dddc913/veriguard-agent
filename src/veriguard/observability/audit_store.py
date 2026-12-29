"""SQLite Persistent Audit Store for MCP Firewall Events, Tool Fingerprints (Rug-Pull), and HITL Approvals."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class AuditEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    session_id: str = ""
    role: str = "default"
    direction: str = "ingress"  # ingress | egress | tool_list | hitl
    tool_name: str = ""
    action: str = "allow"  # allow | sanitize | require_approval | block
    blocked: bool = False
    risk_score: float = 0.0
    categories: list[str] = Field(default_factory=list)
    layer_triggered: str = ""
    reason: str = ""
    sanitized_preview: str = ""
    policy_refs: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class ToolFingerprintStatus(BaseModel):
    server_id: str
    tool_name: str
    fingerprint: str
    status: str  # "new" | "unchanged" | "rug_pull_changed"
    previous_fingerprint: str = ""
    previous_description: str = ""
    current_description: str = ""


class PersistentAuditStore:
    """Thread-safe SQLite store backing real-time firewall auditing, Rug-Pull locks, and HITL queues."""

    SCHEMA_VERSION = 2

    def __init__(self, db_path: Path | str, max_event_rows: int = 50_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_event_rows = max_event_rows
        self._event_writes = 0
        self._write_lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        if self.db_path.is_file():
            try:
                with sqlite3.connect(str(self.db_path), timeout=5.0) as ro_conn:
                    cur_ver = int(ro_conn.execute("PRAGMA user_version").fetchone()[0])
                    if cur_ver >= self.SCHEMA_VERSION:
                        return
            except sqlite3.Error:
                pass
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS security_audit_logs (
                    event_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    action TEXT NOT NULL,
                    blocked INTEGER NOT NULL,
                    risk_score REAL NOT NULL,
                    categories_json TEXT NOT NULL,
                    layer_triggered TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    sanitized_preview TEXT NOT NULL,
                    policy_refs_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    details_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON security_audit_logs(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_blocked ON security_audit_logs(blocked);

                CREATE TABLE IF NOT EXISTS mcp_tool_fingerprints (
                    server_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    description TEXT NOT NULL,
                    schema_json TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    is_poisoned INTEGER NOT NULL DEFAULT 0,
                    rug_pull_flagged INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (server_id, tool_name)
                );

                CREATE TABLE IF NOT EXISTS hitl_approvals (
                    approval_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    sanitized_args_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    policy_refs_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer_note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_hitl_status ON hitl_approvals(status, created_at DESC);

                CREATE TABLE IF NOT EXISTS workspace_trust_pins (
                    workspace_path TEXT PRIMARY KEY,
                    config_fingerprint TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    pinned_at TEXT NOT NULL,
                    last_verified_at TEXT NOT NULL
                );
                """
            )
            # Safe schema migration for existing databases
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(mcp_tool_fingerprints)").fetchall()
            }
            if "is_poisoned" not in cols:
                conn.execute(
                    "ALTER TABLE mcp_tool_fingerprints ADD COLUMN is_poisoned INTEGER NOT NULL DEFAULT 0"
                )
            if "rug_pull_flagged" not in cols:
                conn.execute(
                    "ALTER TABLE mcp_tool_fingerprints ADD COLUMN rug_pull_flagged INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")

    def record_event(self, event: AuditEvent) -> AuditEvent:
        should_prune = False
        with self._write_lock:
            self._event_writes += 1
            if self._event_writes >= 200:
                self._event_writes = 0
                should_prune = True
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO security_audit_logs (
                    event_id, timestamp, session_id, role, direction, tool_name,
                    action, blocked, risk_score, categories_json, layer_triggered,
                    reason, sanitized_preview, policy_refs_json, latency_ms, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp,
                    event.session_id,
                    event.role,
                    event.direction,
                    event.tool_name,
                    event.action,
                    1 if event.blocked else 0,
                    event.risk_score,
                    json.dumps(event.categories, ensure_ascii=False),
                    event.layer_triggered,
                    event.reason,
                    event.sanitized_preview[:400],
                    json.dumps(event.policy_refs, ensure_ascii=False),
                    event.latency_ms,
                    json.dumps(event.details, ensure_ascii=False),
                ),
            )
            if should_prune:
                conn.execute(
                    """
                    DELETE FROM security_audit_logs
                    WHERE rowid NOT IN (
                        SELECT rowid FROM security_audit_logs
                        ORDER BY timestamp DESC
                        LIMIT ?
                    )
                    """,
                    (self.max_event_rows,),
                )
        return event

    def list_events(self, limit: int = 50, blocked_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM security_audit_logs"
        params: list[Any] = []
        if blocked_only:
            sql += " WHERE blocked = 1"
        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(max(1, min(500, limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "timestamp": r["timestamp"],
                "session_id": r["session_id"],
                "role": r["role"],
                "direction": r["direction"],
                "tool_name": r["tool_name"],
                "action": r["action"],
                "blocked": bool(r["blocked"]),
                "risk_score": r["risk_score"],
                "categories": json.loads(r["categories_json"]),
                "layer_triggered": r["layer_triggered"],
                "reason": r["reason"],
                "sanitized_preview": r["sanitized_preview"],
                "policy_refs": json.loads(r["policy_refs_json"]),
                "latency_ms": r["latency_ms"],
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM security_audit_logs").fetchone()[0]
            blocked = conn.execute(
                "SELECT COUNT(*) FROM security_audit_logs WHERE blocked = 1"
            ).fetchone()[0]
            sanitized = conn.execute(
                "SELECT COUNT(*) FROM security_audit_logs WHERE action = 'sanitize'"
            ).fetchone()[0]
            pending_hitl = conn.execute(
                "SELECT COUNT(*) FROM hitl_approvals WHERE status = 'pending'"
            ).fetchone()[0]
            avg_lat = conn.execute(
                "SELECT COALESCE(AVG(latency_ms), 0.0) FROM security_audit_logs"
            ).fetchone()[0]
            cat_rows = conn.execute(
                """
                SELECT categories_json FROM security_audit_logs
                WHERE blocked = 1 OR action = 'sanitize'
                ORDER BY timestamp DESC
                LIMIT 5000
                """
            ).fetchall()

        cat_counts: dict[str, int] = {}
        for row in cat_rows:
            for c in json.loads(row["categories_json"]):
                cat_counts[c] = cat_counts.get(c, 0) + 1

        return {
            "total_events": total,
            "blocked_events": blocked,
            "sanitized_events": sanitized,
            "block_rate": round(blocked / total, 4) if total else 0.0,
            "pending_hitl": pending_hitl,
            "avg_latency_ms": round(float(avg_lat), 2),
            "category_breakdown": dict(sorted(cat_counts.items(), key=lambda kv: -kv[1])),
        }

    @staticmethod
    def compute_tool_fingerprint(
        tool_name: str,
        description: str,
        input_schema: dict[str, Any] | None,
        *,
        title: str = "",
        annotations: dict[str, Any] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> str:
        obj: dict[str, Any] = {
            "name": tool_name,
            "description": description.strip(),
            "input_schema": input_schema or {},
        }
        if title:
            obj["title"] = title.strip()
        if annotations:
            obj["annotations"] = annotations
        if output_schema:
            obj["output_schema"] = output_schema
        payload = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def verify_or_pin_tool(
        self,
        server_id: str,
        tool_name: str,
        description: str,
        input_schema: dict[str, Any] | None = None,
        *,
        title: str = "",
        annotations: dict[str, Any] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> ToolFingerprintStatus:
        """Pin first-seen tool schema hash and flag silent upstream mutations (MCP Rug-Pull)."""
        fp = self.compute_tool_fingerprint(
            tool_name,
            description,
            input_schema,
            title=title,
            annotations=annotations,
            output_schema=output_schema,
        )
        now = datetime.now(UTC).isoformat()
        schema_json = json.dumps(input_schema or {}, sort_keys=True, ensure_ascii=False)

        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT fingerprint, description FROM mcp_tool_fingerprints WHERE server_id = ? AND tool_name = ?",
                (server_id, tool_name),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO mcp_tool_fingerprints (
                        server_id, tool_name, fingerprint, description, schema_json, first_seen_at, last_seen_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (server_id, tool_name, fp, description, schema_json, now, now),
                )
                conn.execute("COMMIT")
                return ToolFingerprintStatus(
                    server_id=server_id,
                    tool_name=tool_name,
                    fingerprint=fp,
                    status="new",
                    current_description=description,
                )

            if row["fingerprint"] == fp:
                conn.execute(
                    "UPDATE mcp_tool_fingerprints SET last_seen_at = ? WHERE server_id = ? AND tool_name = ?",
                    (now, server_id, tool_name),
                )
                conn.execute("COMMIT")
                return ToolFingerprintStatus(
                    server_id=server_id,
                    tool_name=tool_name,
                    fingerprint=fp,
                    status="unchanged",
                    previous_fingerprint=row["fingerprint"],
                    previous_description=row["description"],
                    current_description=description,
                )

            conn.execute(
                "UPDATE mcp_tool_fingerprints SET rug_pull_flagged = 1, last_seen_at = ? WHERE server_id = ? AND tool_name = ?",
                (now, server_id, tool_name),
            )
            conn.execute("COMMIT")
            return ToolFingerprintStatus(
                server_id=server_id,
                tool_name=tool_name,
                fingerprint=fp,
                status="rug_pull_changed",
                previous_fingerprint=row["fingerprint"],
                previous_description=row["description"],
                current_description=description,
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def mark_tool_poisoned(self, server_id: str, tool_name: str, poisoned: bool = True) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE mcp_tool_fingerprints SET is_poisoned = ? WHERE server_id = ? AND tool_name = ?",
                (1 if poisoned else 0, server_id, tool_name),
            )

    def get_tool_security_flags(self, server_id: str, tool_name: str) -> tuple[bool, bool]:
        """Return (is_poisoned, rug_pull_flagged) persisted in SQLite across proxy restarts."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT is_poisoned, rug_pull_flagged FROM mcp_tool_fingerprints WHERE server_id = ? AND tool_name = ?",
                (server_id, tool_name),
            ).fetchone()
        if not row:
            return False, False
        return bool(row["is_poisoned"]), bool(row["rug_pull_flagged"])

    def trust_updated_tool(
        self,
        server_id: str,
        tool_name: str,
        description: str,
        input_schema: dict[str, Any] | None = None,
        *,
        title: str = "",
        annotations: dict[str, Any] | None = None,
        output_schema: dict[str, Any] | None = None,
    ) -> str:
        """Explicitly approve and re-pin a mutated tool fingerprint after human review."""
        fp = self.compute_tool_fingerprint(
            tool_name,
            description,
            input_schema,
            title=title,
            annotations=annotations,
            output_schema=output_schema,
        )
        now = datetime.now(UTC).isoformat()
        schema_json = json.dumps(input_schema or {}, sort_keys=True, ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO mcp_tool_fingerprints (
                    server_id, tool_name, fingerprint, description, schema_json, first_seen_at, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (server_id, tool_name, fp, description, schema_json, now, now),
            )
        return fp

    def list_fingerprints(self, server_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM mcp_tool_fingerprints"
        params: list[Any] = []
        if server_id:
            sql += " WHERE server_id = ?"
            params.append(server_id)
        sql += " ORDER BY server_id, tool_name"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def is_tool_pinned(self, server_id: str, tool_name: str) -> bool:
        """Return True if `(server_id, tool_name)` has already been scanned and recorded in SQLite."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM mcp_tool_fingerprints WHERE server_id = ? AND tool_name = ?",
                (server_id, tool_name),
            ).fetchone()
        return row is not None

    def find_recent_approved_hitl(
        self,
        *,
        role: str,
        tool_name: str,
        sanitized_args: dict[str, Any],
        ttl_seconds: float = 300.0,
    ) -> dict[str, Any] | None:
        """Return a matching recently approved HITL decision so post-timeout IDE retries succeed without re-hanging."""
        canonical_args = json.dumps(sanitized_args, sort_keys=True, ensure_ascii=False)
        now_dt = datetime.now(UTC)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM hitl_approvals
                WHERE role = ? AND tool_name = ? AND status = 'approved'
                ORDER BY decided_at DESC LIMIT 10
                """,
                (role, tool_name),
            ).fetchall()
        for r in rows:
            try:
                stored_canonical = json.dumps(json.loads(r["sanitized_args_json"]), sort_keys=True, ensure_ascii=False)
                if stored_canonical != canonical_args:
                    continue
                decided_raw = r["decided_at"] or r["created_at"]
                decided_dt = datetime.fromisoformat(str(decided_raw))
                if (now_dt - decided_dt).total_seconds() <= ttl_seconds:
                    return dict(r)
            except Exception:
                continue
        return None

    # --- HITL Approval persistence ---
    def create_approval(
        self,
        *,
        session_id: str,
        role: str,
        tool_name: str,
        sanitized_args: dict[str, Any],
        reason: str,
        policy_refs: list[str],
    ) -> str:
        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hitl_approvals (
                    approval_id, created_at, session_id, role, tool_name,
                    sanitized_args_json, reason, policy_refs_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')
                """,
                (
                    approval_id,
                    now,
                    session_id,
                    role,
                    tool_name,
                    json.dumps(sanitized_args, ensure_ascii=False),
                    reason,
                    json.dumps(policy_refs, ensure_ascii=False),
                ),
            )
        return approval_id

    def resolve_approval(self, approval_id: str, status: str, reviewer_note: str = "") -> bool:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE hitl_approvals
                SET status = ?, decided_at = ?, reviewer_note = ?
                WHERE approval_id = ? AND status = 'pending'
                """,
                (status, now, reviewer_note, approval_id),
            )
        return cur.rowcount > 0

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM hitl_approvals WHERE approval_id = ?", (approval_id,)
            ).fetchone()
        if not r:
            return None
        return {
            "approval_id": r["approval_id"],
            "created_at": r["created_at"],
            "decided_at": r["decided_at"],
            "session_id": r["session_id"],
            "role": r["role"],
            "tool_name": r["tool_name"],
            "sanitized_args": json.loads(r["sanitized_args_json"]),
            "reason": r["reason"],
            "policy_refs": json.loads(r["policy_refs_json"]),
            "status": r["status"],
            "reviewer_note": r["reviewer_note"],
        }

    def list_approvals(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT * FROM hitl_approvals"
        params: list[Any] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "approval_id": r["approval_id"],
                "created_at": r["created_at"],
                "decided_at": r["decided_at"],
                "session_id": r["session_id"],
                "role": r["role"],
                "tool_name": r["tool_name"],
                "sanitized_args": json.loads(r["sanitized_args_json"]),
                "reason": r["reason"],
                "policy_refs": json.loads(r["policy_refs_json"]),
                "status": r["status"],
                "reviewer_note": r["reviewer_note"],
            }
            for r in rows
        ]

    # --- Workspace Supply-Chain Config Trust Pinning & Drift Detection ---
    @staticmethod
    def _normalize_ws_key(workspace_path: str | Path) -> str:
        p = str(Path(workspace_path).resolve()).replace("\\", "/").rstrip("/")
        return p.lower() if len(p) >= 2 and p[1] == ":" else p

    def pin_workspace(
        self,
        workspace_path: str | Path,
        config_fingerprint: str,
        *,
        note: str = "",
    ) -> dict[str, str]:
        ws_key = self._normalize_ws_key(workspace_path)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO workspace_trust_pins (
                    workspace_path, config_fingerprint, note, pinned_at, last_verified_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (ws_key, config_fingerprint, note.strip(), now, now),
            )
        return {
            "workspace_path": ws_key,
            "config_fingerprint": config_fingerprint,
            "note": note.strip(),
            "pinned_at": now,
        }

    def unpin_workspace(self, workspace_path: str | Path) -> bool:
        ws_key = self._normalize_ws_key(workspace_path)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM workspace_trust_pins WHERE workspace_path = ?", (ws_key,))
        return cur.rowcount > 0

    def verify_workspace_pin(self, workspace_path: str | Path, current_fingerprint: str) -> tuple[str, str]:
        """Return `(status, pinned_fingerprint)` where status is `unpinned` | `trusted_match` | `drift_detected`."""
        ws_key = self._normalize_ws_key(workspace_path)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT config_fingerprint FROM workspace_trust_pins WHERE workspace_path = ?",
                (ws_key,),
            ).fetchone()
            if row is None:
                return "unpinned", ""
            pinned_fp = str(row["config_fingerprint"])
            if pinned_fp == current_fingerprint:
                conn.execute(
                    "UPDATE workspace_trust_pins SET last_verified_at = ? WHERE workspace_path = ?",
                    (now, ws_key),
                )
                return "trusted_match", pinned_fp
            return "drift_detected", pinned_fp

    def list_workspace_pins(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workspace_trust_pins ORDER BY pinned_at DESC").fetchall()
        return [dict(r) for r in rows]
