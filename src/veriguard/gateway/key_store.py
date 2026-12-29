"""SQLite Persistent Store for Relay Virtual API Keys, Strike Auto-Ban, Quotas & 3-Lane Traffic Logs."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import secrets
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def _parse_utc_iso(raw: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


class RelayKeyRecord(BaseModel):
    key_id: str
    key_prefix: str
    label: str
    profile: str = "strict"
    mode: Literal["inherit", "enforce", "shadow"] = "inherit"
    status: str = "active"  # active | quarantined | banned
    strikes: int = 0
    quarantine_after_strikes: int = 2
    ban_after_strikes: int = 4
    daily_token_limit: int = 200_000
    daily_tokens_used: int = 0
    tokens_reset_date: str = ""
    allowed_models: list[str] = Field(default_factory=list)
    rpm_limit: int = 60
    created_at: str = ""
    expires_at: str = ""
    last_used_at: str = ""
    last_strike_at: str = ""
    last_violation_reason: str = ""

    def is_expired(self, now_dt: datetime | None = None) -> bool:
        if not self.expires_at:
            return False
        exp = _parse_utc_iso(self.expires_at)
        if exp is None:
            # Fail closed on corrupted/unparseable expiration timestamp
            return True
        return (now_dt or datetime.now(UTC)) >= exp

    def is_model_allowed(self, model: str) -> bool:
        if not self.allowed_models or not model:
            return True
        target = model.strip().lower()
        return any(
            fnmatch.fnmatch(target, pat.strip().lower())
            for pat in self.allowed_models
            if pat.strip()
        )


class RelayTrafficEvent(BaseModel):
    request_id: str = Field(default_factory=lambda: f"req_{uuid.uuid4().hex[:12]}")
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    key_id: str = "anonymous"
    key_label: str = "anonymous"
    requested_model: str = ""
    routed_lane: str = "primary"  # primary | quarantine | blocked
    upstream_target: str = ""
    risk_score: float = 0.0
    categories: list[str] = Field(default_factory=list)
    layer_triggered: str = "PASS"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    guard_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    reason: str = ""
    sanitized_preview: str = ""


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _today_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class RelayKeyStore:
    """Thread-safe SQLite store managing downstream user keys, strike auto-ban, quotas & 3-lane logs."""

    def __init__(
        self,
        db_path: Path | str,
        max_log_rows: int = 50_000,
        strike_decay_hours: float = 24.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_log_rows = max_log_rows
        self.strike_decay_hours = max(0.0, float(strike_decay_hours))
        self._lock = threading.Lock()
        self._rpm_windows: OrderedDict[str, deque[float]] = OrderedDict()
        self._max_rpm_buckets = 10_000
        self._key_count_cache: int | None = None
        self._traffic_writes = 0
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
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS relay_api_keys (
                    key_id TEXT PRIMARY KEY,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT UNIQUE NOT NULL,
                    label TEXT NOT NULL,
                    profile TEXT NOT NULL DEFAULT 'strict',
                    mode TEXT NOT NULL DEFAULT 'inherit',
                    status TEXT NOT NULL DEFAULT 'active',
                    strikes INTEGER NOT NULL DEFAULT 0,
                    quarantine_after_strikes INTEGER NOT NULL DEFAULT 2,
                    ban_after_strikes INTEGER NOT NULL DEFAULT 4,
                    daily_token_limit INTEGER NOT NULL DEFAULT 200000,
                    daily_tokens_used INTEGER NOT NULL DEFAULT 0,
                    tokens_reset_date TEXT NOT NULL,
                    allowed_models_json TEXT NOT NULL DEFAULT '[]',
                    rpm_limit INTEGER NOT NULL DEFAULT 60,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL DEFAULT '',
                    last_used_at TEXT NOT NULL DEFAULT '',
                    last_strike_at TEXT NOT NULL DEFAULT '',
                    last_violation_reason TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS relay_traffic_logs (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    key_id TEXT NOT NULL,
                    key_label TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    routed_lane TEXT NOT NULL,
                    upstream_target TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    categories_json TEXT NOT NULL,
                    layer_triggered TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    guard_latency_ms REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    reason TEXT NOT NULL,
                    sanitized_preview TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_relay_ts ON relay_traffic_logs(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_relay_lane ON relay_traffic_logs(routed_lane);
                """
            )
            # Safe schema migration for existing SQLite databases
            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(relay_api_keys)").fetchall()
            }
            if "last_strike_at" not in cols:
                conn.execute(
                    "ALTER TABLE relay_api_keys ADD COLUMN last_strike_at TEXT NOT NULL DEFAULT ''"
                )
            if "mode" not in cols:
                conn.execute(
                    "ALTER TABLE relay_api_keys ADD COLUMN mode TEXT NOT NULL DEFAULT 'inherit'"
                )
            if "expires_at" not in cols:
                conn.execute(
                    "ALTER TABLE relay_api_keys ADD COLUMN expires_at TEXT NOT NULL DEFAULT ''"
                )

    @staticmethod
    def compute_decayed_state(
        *,
        strikes: int,
        status: str,
        quarantine_after_strikes: int,
        last_strike_at: str,
        decay_hours: float,
        now_dt: datetime | None = None,
    ) -> tuple[int, str, bool]:
        """Decay strikes linearly over time for non-banned keys; auto-recover quarantined keys when below threshold."""
        if strikes <= 0 or status == "banned" or decay_hours <= 0.0 or not last_strike_at:
            return strikes, status, False
        last_dt = _parse_utc_iso(last_strike_at)
        if last_dt is None:
            return strikes, status, False
        ref_now = now_dt or datetime.now(UTC)
        elapsed_hours = (ref_now - last_dt).total_seconds() / 3600.0
        steps = int(elapsed_hours // decay_hours)
        if steps <= 0:
            return strikes, status, False
        new_strikes = max(0, strikes - steps)
        new_status = status
        if status == "quarantined" and new_strikes < quarantine_after_strikes:
            new_status = "active"
        return new_strikes, new_status, True

    @staticmethod
    def _row_to_key(r: sqlite3.Row) -> RelayKeyRecord:
        keys = r.keys()
        return RelayKeyRecord(
            key_id=r["key_id"],
            key_prefix=r["key_prefix"],
            label=r["label"],
            profile=r["profile"],
            mode=r["mode"] if "mode" in keys and r["mode"] in ("inherit", "enforce", "shadow") else "inherit",
            status=r["status"],
            strikes=int(r["strikes"]),
            quarantine_after_strikes=int(r["quarantine_after_strikes"]),
            ban_after_strikes=int(r["ban_after_strikes"]),
            daily_token_limit=int(r["daily_token_limit"]),
            daily_tokens_used=int(r["daily_tokens_used"]),
            tokens_reset_date=r["tokens_reset_date"],
            allowed_models=json.loads(r["allowed_models_json"]),
            rpm_limit=int(r["rpm_limit"]),
            created_at=r["created_at"],
            expires_at=r["expires_at"] if "expires_at" in keys else "",
            last_used_at=r["last_used_at"],
            last_strike_at=r["last_strike_at"] if "last_strike_at" in keys else "",
            last_violation_reason=r["last_violation_reason"],
        )

    def create_key(
        self,
        *,
        label: str,
        profile: str = "strict",
        mode: Literal["inherit", "enforce", "shadow"] = "inherit",
        daily_token_limit: int = 200_000,
        rpm_limit: int = 60,
        quarantine_after_strikes: int = 2,
        ban_after_strikes: int = 4,
        allowed_models: list[str] | None = None,
        expires_at: str = "",
    ) -> tuple[str, RelayKeyRecord]:
        """Issue a new downstream virtual API key (`vg-live-...`). Returns raw key ONCE."""
        if not label or not label.strip():
            raise ValueError("label must be non-empty")
        if daily_token_limit < 1:
            raise ValueError("daily_token_limit must be >= 1")
        if rpm_limit < 1:
            raise ValueError("rpm_limit must be >= 1")
        if quarantine_after_strikes < 1:
            raise ValueError("quarantine_after_strikes must be >= 1")
        if ban_after_strikes <= quarantine_after_strikes:
            raise ValueError("ban_after_strikes must be strictly greater than quarantine_after_strikes")
        if expires_at.strip() and _parse_utc_iso(expires_at.strip()) is None:
            raise ValueError(f"Invalid ISO-8601 expires_at timestamp: '{expires_at}'")
        raw_key = f"vg-live-{secrets.token_hex(16)}"
        key_id = f"key_{uuid.uuid4().hex[:10]}"
        key_prefix = f"{raw_key[:14]}...{raw_key[-4:]}"
        now = datetime.now(UTC).isoformat()
        today = _today_utc()
        models = list(allowed_models or [])
        eff_mode = mode if mode in ("inherit", "enforce", "shadow") else "inherit"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO relay_api_keys (
                    key_id, key_prefix, key_hash, label, profile, mode, status,
                    strikes, quarantine_after_strikes, ban_after_strikes,
                    daily_token_limit, daily_tokens_used, tokens_reset_date,
                    allowed_models_json, rpm_limit, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'active', 0, ?, ?, ?, 0, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    key_prefix,
                    _hash_key(raw_key),
                    label,
                    profile,
                    eff_mode,
                    quarantine_after_strikes,
                    ban_after_strikes,
                    daily_token_limit,
                    today,
                    json.dumps(models, ensure_ascii=False),
                    rpm_limit,
                    now,
                    expires_at.strip(),
                ),
            )
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
        with self._lock:
            self._key_count_cache = None
        return raw_key, self._row_to_key(row)

    def authenticate(self, raw_key: str) -> RelayKeyRecord | None:
        if not raw_key:
            return None
        h = _hash_key(raw_key.strip())
        today = _today_utc()
        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_hash = ?", (h,)).fetchone()
            if row is None:
                return None
            needs_reset = row["tokens_reset_date"] != today
            # Debounce last_used_at writes (at most once per 60s) to avoid write amplification
            should_touch = not row["last_used_at"]
            if row["last_used_at"]:
                prev_dt = _parse_utc_iso(str(row["last_used_at"]))
                should_touch = True if prev_dt is None else (now_dt - prev_dt).total_seconds() >= 60.0

            dec_strikes, dec_status, decayed = self.compute_decayed_state(
                strikes=int(row["strikes"]),
                status=str(row["status"]),
                quarantine_after_strikes=int(row["quarantine_after_strikes"]),
                last_strike_at=str(row["last_strike_at"]),
                decay_hours=self.strike_decay_hours,
                now_dt=now_dt,
            )

            if decayed:
                # Optimistic CAS guard prevents overwriting a concurrent record_strike() increment/ban
                conn.execute(
                    "UPDATE relay_api_keys SET strikes = ?, status = ?, last_strike_at = ? "
                    "WHERE key_id = ? AND strikes = ? AND last_strike_at = ?",
                    (
                        dec_strikes,
                        dec_status,
                        (now if dec_strikes > 0 else ""),
                        row["key_id"],
                        int(row["strikes"]),
                        str(row["last_strike_at"]),
                    ),
                )

            if needs_reset:
                conn.execute(
                    "UPDATE relay_api_keys SET daily_tokens_used = 0, tokens_reset_date = ?, last_used_at = ? "
                    "WHERE key_id = ? AND tokens_reset_date != ?",
                    (today, now, row["key_id"], today),
                )
            elif should_touch:
                conn.execute(
                    "UPDATE relay_api_keys SET last_used_at = ? WHERE key_id = ?",
                    (now, row["key_id"]),
                )
            elif not decayed:
                return self._row_to_key(row)

            refreshed = conn.execute(
                "SELECT * FROM relay_api_keys WHERE key_id = ?", (row["key_id"],)
            ).fetchone()
        return self._row_to_key(refreshed)

    def get_key(self, key_id: str) -> RelayKeyRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
        return self._row_to_key(row) if row else None

    def list_keys(self, limit: int = 100) -> list[RelayKeyRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM relay_api_keys ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_key(r) for r in rows]

    def count_keys(self) -> int:
        with self._lock:
            if self._key_count_cache is not None and self._key_count_cache > 0:
                return self._key_count_cache
        with self._connect() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM relay_api_keys").fetchone()[0])
        with self._lock:
            self._key_count_cache = cnt
        return cnt

    def check_rpm(self, key_id: str, rpm_limit: int) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._rpm_windows) > 500:
                stale = [k for k, dq in self._rpm_windows.items() if not dq or (now - dq[-1]) > 120.0]
                for k in stale:
                    self._rpm_windows.pop(k, None)
            win = self._rpm_windows.get(key_id)
            if win is None:
                while len(self._rpm_windows) >= self._max_rpm_buckets:
                    self._rpm_windows.popitem(last=False)
                win = deque()
                self._rpm_windows[key_id] = win
            else:
                self._rpm_windows.move_to_end(key_id)
            while win and (now - win[0]) > 60.0:
                win.popleft()
            if len(win) >= rpm_limit:
                return False
            win.append(now)
            return True

    def record_strike(self, key_id: str, reason: str) -> RelayKeyRecord | None:
        """Atomically increment violation strike counter and auto-quarantine or auto-ban repeat offenders."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return None
            now_dt = datetime.now(UTC)
            now_iso = now_dt.isoformat()
            base_strikes, status, _ = self.compute_decayed_state(
                strikes=int(row["strikes"]),
                status=str(row["status"]),
                quarantine_after_strikes=int(row["quarantine_after_strikes"]),
                last_strike_at=str(row["last_strike_at"]),
                decay_hours=self.strike_decay_hours,
                now_dt=now_dt,
            )
            new_strikes = base_strikes + 1
            if new_strikes >= int(row["ban_after_strikes"]):
                status = "banned"
            elif new_strikes >= int(row["quarantine_after_strikes"]) and status == "active":
                status = "quarantined"
            conn.execute(
                """
                UPDATE relay_api_keys
                SET strikes = ?, status = ?, last_strike_at = ?, last_violation_reason = ?
                WHERE key_id = ?
                """,
                (new_strikes, status, now_iso, reason[:300], key_id),
            )
            updated = conn.execute(
                "SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)
            ).fetchone()
            conn.execute("COMMIT")
            return self._row_to_key(updated)
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def set_status(
        self, key_id: str, status: str, *, reset_strikes: bool = False
    ) -> RelayKeyRecord | None:
        with self._connect() as conn:
            if reset_strikes:
                cur = conn.execute(
                    "UPDATE relay_api_keys SET status = ?, strikes = 0, last_strike_at = '', last_violation_reason = '' WHERE key_id = ?",
                    (status, key_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE relay_api_keys SET status = ? WHERE key_id = ?", (status, key_id)
                )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
        return self._row_to_key(row) if row else None

    def decay_one_strike(self, key_id: str) -> RelayKeyRecord | None:
        """Appeal/review helper: decrement strikes by 1 and restore quarantined key if below threshold."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
            if row is None:
                return None
            new_strikes = max(0, int(row["strikes"]) - 1)
            new_status = str(row["status"])
            if new_status == "quarantined" and new_strikes < int(row["quarantine_after_strikes"]):
                new_status = "active"
            conn.execute(
                "UPDATE relay_api_keys SET strikes = ?, status = ?, last_strike_at = ? WHERE key_id = ?",
                (new_strikes, new_status, ("" if new_strikes == 0 else str(row["last_strike_at"])), key_id),
            )
            updated = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
        return self._row_to_key(updated) if updated else None

    def set_mode(
        self, key_id: str, mode: Literal["inherit", "enforce", "shadow"]
    ) -> RelayKeyRecord | None:
        eff_mode = mode if mode in ("inherit", "enforce", "shadow") else "inherit"
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE relay_api_keys SET mode = ? WHERE key_id = ?", (eff_mode, key_id)
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
        return self._row_to_key(row) if row else None

    def rotate_key(self, key_id: str) -> tuple[str, RelayKeyRecord] | None:
        """Atomically replace a key's secret hash while preserving quotas, profile, and metadata."""
        raw_key = f"vg-live-{secrets.token_hex(16)}"
        key_prefix = f"{raw_key[:14]}...{raw_key[-4:]}"
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE relay_api_keys SET key_hash = ?, key_prefix = ? WHERE key_id = ?",
                (_hash_key(raw_key), key_prefix, key_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM relay_api_keys WHERE key_id = ?", (key_id,)).fetchone()
        return (raw_key, self._row_to_key(row)) if row else None

    def reserve_tokens(self, key_id: str, estimated_tokens: int) -> bool:
        """Atomically check & reserve estimated tokens against daily_token_limit to prevent quota races."""
        if estimated_tokens <= 0 or key_id == "anonymous":
            return True
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT daily_tokens_used, daily_token_limit FROM relay_api_keys WHERE key_id = ?",
                (key_id,),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                return True
            if int(row["daily_tokens_used"]) + estimated_tokens > int(row["daily_token_limit"]):
                conn.execute("ROLLBACK")
                return False
            conn.execute(
                "UPDATE relay_api_keys SET daily_tokens_used = daily_tokens_used + ? WHERE key_id = ?",
                (estimated_tokens, key_id),
            )
            conn.execute("COMMIT")
            return True
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def consume_tokens(self, key_id: str, tokens: int) -> None:
        if tokens == 0 or key_id == "anonymous":
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE relay_api_keys SET daily_tokens_used = MAX(0, daily_tokens_used + ?) WHERE key_id = ?",
                (tokens, key_id),
            )

    def record_traffic(self, evt: RelayTrafficEvent) -> RelayTrafficEvent:
        with self._lock:
            self._traffic_writes += 1
            should_prune = self._traffic_writes >= 256
            if should_prune:
                self._traffic_writes = 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO relay_traffic_logs (
                    request_id, timestamp, key_id, key_label, requested_model,
                    routed_lane, upstream_target, risk_score, categories_json,
                    layer_triggered, prompt_tokens, completion_tokens,
                    guard_latency_ms, total_latency_ms, reason, sanitized_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    evt.request_id,
                    evt.timestamp,
                    evt.key_id,
                    evt.key_label,
                    evt.requested_model,
                    evt.routed_lane,
                    evt.upstream_target,
                    evt.risk_score,
                    json.dumps(evt.categories, ensure_ascii=False),
                    evt.layer_triggered,
                    evt.prompt_tokens,
                    evt.completion_tokens,
                    evt.guard_latency_ms,
                    evt.total_latency_ms,
                    evt.reason[:400],
                    evt.sanitized_preview[:300],
                ),
            )
            if should_prune:
                conn.execute(
                    """
                    DELETE FROM relay_traffic_logs
                    WHERE rowid NOT IN (
                        SELECT rowid FROM relay_traffic_logs
                        ORDER BY timestamp DESC
                        LIMIT ?
                    )
                    """,
                    (self.max_log_rows,),
                )
        return evt

    def list_traffic(self, limit: int = 50, lane: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM relay_traffic_logs"
        params: list[Any] = []
        if lane:
            sql += " WHERE routed_lane = ?"
            params.append(lane)
        sql += " ORDER BY timestamp DESC LIMIT ?"
        params.append(max(1, min(500, limit)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "request_id": r["request_id"],
                "timestamp": r["timestamp"],
                "key_id": r["key_id"],
                "key_label": r["key_label"],
                "requested_model": r["requested_model"],
                "routed_lane": r["routed_lane"],
                "upstream_target": r["upstream_target"],
                "risk_score": r["risk_score"],
                "categories": json.loads(r["categories_json"]),
                "layer_triggered": r["layer_triggered"],
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "guard_latency_ms": r["guard_latency_ms"],
                "total_latency_ms": r["total_latency_ms"],
                "reason": r["reason"],
                "sanitized_preview": r["sanitized_preview"],
            }
            for r in rows
        ]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM relay_traffic_logs").fetchone()[0]
            primary = conn.execute(
                "SELECT COUNT(*) FROM relay_traffic_logs WHERE routed_lane = 'primary'"
            ).fetchone()[0]
            quarantine = conn.execute(
                "SELECT COUNT(*) FROM relay_traffic_logs WHERE routed_lane = 'quarantine'"
            ).fetchone()[0]
            blocked = conn.execute(
                "SELECT COUNT(*) FROM relay_traffic_logs WHERE routed_lane = 'blocked'"
            ).fetchone()[0]
            avg_guard_ms = conn.execute(
                "SELECT COALESCE(AVG(guard_latency_ms), 0.0) FROM relay_traffic_logs"
            ).fetchone()[0]
            active_keys = conn.execute(
                "SELECT COUNT(*) FROM relay_api_keys WHERE status = 'active'"
            ).fetchone()[0]
            quar_keys = conn.execute(
                "SELECT COUNT(*) FROM relay_api_keys WHERE status = 'quarantined'"
            ).fetchone()[0]
            banned_keys = conn.execute(
                "SELECT COUNT(*) FROM relay_api_keys WHERE status = 'banned'"
            ).fetchone()[0]
            offenders = conn.execute(
                """
                SELECT key_id, label, status, strikes, ban_after_strikes, last_violation_reason
                FROM relay_api_keys
                WHERE strikes > 0
                ORDER BY strikes DESC
                LIMIT 10
                """
            ).fetchall()
            cat_rows = conn.execute(
                """
                SELECT categories_json FROM relay_traffic_logs
                WHERE routed_lane IN ('quarantine', 'blocked')
                ORDER BY timestamp DESC
                LIMIT 5000
                """
            ).fetchall()

        cat_counts: dict[str, int] = {}
        for row in cat_rows:
            for c in json.loads(row["categories_json"]):
                cat_counts[c] = cat_counts.get(c, 0) + 1

        return {
            "total_requests": total,
            "primary_count": primary,
            "quarantine_count": quarantine,
            "blocked_count": blocked,
            "isolated_total": quarantine + blocked,
            "isolation_rate": round((quarantine + blocked) / total, 4) if total else 0.0,
            "avg_guard_latency_ms": round(float(avg_guard_ms), 2),
            "keys": {
                "active": active_keys,
                "quarantined": quar_keys,
                "banned": banned_keys,
            },
            "category_breakdown": dict(sorted(cat_counts.items(), key=lambda kv: -kv[1])),
            "top_offenders": [dict(r) for r in offenders],
        }
