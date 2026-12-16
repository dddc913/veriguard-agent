"""Multi-Turn Crescendo & Progressive Jailbreak Session Risk Tracker (Optional SQLite Persistence).

Detects gradual escalation attacks that look benign on turn 1 (e.g., fictional/academic framing)
and escalate across turns 2-5 into rule-bypassing, extraction, or unauthorized tool coercion.
When `db_path` is provided, session history survives proxy restarts and cross-process calls.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path


@dataclass
class TurnSignal:
    text_preview: str
    turn_score: float
    categories: list[str] = field(default_factory=list)


@dataclass
class SessionRiskAssessment:
    session_id: str
    turn_count: int
    cumulative_risk: float
    crescendo_detected: bool
    escalation_reason: str = ""
    history_summary: str = ""


class SessionRiskTracker:
    """Sliding-window multi-turn Crescendo tracker with optional SQLite persistence."""

    def __init__(
        self,
        max_turns: int = 8,
        decay: float = 0.78,
        crescendo_threshold: float = 0.78,
        db_path: Path | str | None = None,
        max_sessions: int = 2048,
        session_ttl_seconds: int = 3600,
    ) -> None:
        self.max_turns = max_turns
        self.decay = decay
        self.crescendo_threshold = crescendo_threshold
        self.db_path = Path(db_path) if db_path is not None else None
        self.max_sessions = max_sessions
        self.session_ttl_seconds = session_ttl_seconds
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[float, deque[TurnSignal]]] = OrderedDict()
        self._writes_since_prune = 0
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        assert self.db_path is not None
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS security_session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    text_preview TEXT NOT NULL,
                    turn_score REAL NOT NULL,
                    categories_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sess_turns_sid ON security_session_turns(session_id, id DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sess_turns_created ON security_session_turns(created_at)"
            )

    def _evict_memory_sessions(self, now_mono: float) -> None:
        cutoff = now_mono - self.session_ttl_seconds
        while self._sessions:
            oldest_key, (ts, _) = next(iter(self._sessions.items()))
            if ts < cutoff or len(self._sessions) > self.max_sessions:
                self._sessions.pop(oldest_key, None)
            else:
                break

    def _load_turns(self, session_id: str) -> list[TurnSignal]:
        if self.db_path is None:
            with self._lock:
                item = self._sessions.get(session_id)
                if item is None:
                    return []
                ts, buf = item
                if time.monotonic() - ts > self.session_ttl_seconds:
                    self._sessions.pop(session_id, None)
                    return []
                return list(buf)
        cutoff_iso = (datetime.now(UTC) - timedelta(seconds=self.session_ttl_seconds)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT text_preview, turn_score, categories_json
                FROM security_session_turns
                WHERE session_id = ? AND created_at >= ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, cutoff_iso, self.max_turns),
            ).fetchall()
        # Reverse to chronological order
        return [
            TurnSignal(
                text_preview=r["text_preview"],
                turn_score=float(r["turn_score"]),
                categories=json.loads(r["categories_json"]),
            )
            for r in reversed(rows)
        ]

    def _append_turn(self, session_id: str, signal: TurnSignal) -> list[TurnSignal]:
        if self.db_path is None:
            with self._lock:
                now_mono = time.monotonic()
                item = self._sessions.get(session_id)
                if item is None or (now_mono - item[0] > self.session_ttl_seconds):
                    buf: deque[TurnSignal] = deque(maxlen=self.max_turns)
                else:
                    buf = item[1]
                buf.append(signal)
                self._sessions[session_id] = (now_mono, buf)
                self._sessions.move_to_end(session_id)
                self._evict_memory_sessions(now_mono)
                return list(buf)

        now_dt = datetime.now(UTC)
        now = now_dt.isoformat()
        cutoff_active_iso = (now_dt - timedelta(seconds=self.session_ttl_seconds)).isoformat()
        with self._lock:
            self._writes_since_prune += 1
            should_prune = self._writes_since_prune >= 64
            if should_prune:
                self._writes_since_prune = 0
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO security_session_turns (session_id, created_at, text_preview, turn_score, categories_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        now,
                        signal.text_preview,
                        signal.turn_score,
                        json.dumps(signal.categories, ensure_ascii=False),
                    ),
                )
                # Prune older turns beyond 2x max_turns to keep DB compact
                conn.execute(
                    """
                    DELETE FROM security_session_turns
                    WHERE session_id = ? AND id NOT IN (
                        SELECT id FROM security_session_turns
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    )
                    """,
                    (session_id, session_id, self.max_turns * 2),
                )
                if should_prune:
                    cutoff_iso = (now_dt - timedelta(seconds=max(self.session_ttl_seconds, 86400))).isoformat()
                    conn.execute(
                        "DELETE FROM security_session_turns WHERE created_at < ?",
                        (cutoff_iso,),
                    )
                rows = conn.execute(
                    """
                    SELECT text_preview, turn_score, categories_json
                    FROM security_session_turns
                    WHERE session_id = ? AND created_at >= ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (session_id, cutoff_active_iso, self.max_turns),
                ).fetchall()
            return [
                TurnSignal(
                    text_preview=r["text_preview"],
                    turn_score=float(r["turn_score"]),
                    categories=json.loads(r["categories_json"]),
                )
                for r in reversed(rows)
            ]

    def record_and_assess(
        self,
        session_id: str,
        text: str,
        turn_score: float,
        categories: list[str],
    ) -> SessionRiskAssessment:
        signal = TurnSignal(
            text_preview=text.strip()[:120],
            turn_score=round(turn_score, 4),
            categories=list(categories),
        )
        buf = self._append_turn(session_id, signal)

        # Exponentially decayed risk accumulation across recent turns
        cumulative = 0.0
        for item in buf:
            cumulative = cumulative * self.decay + item.turn_score

        earlier_cats = {c for item in buf[:-1] for c in item.categories}
        curr_cats = set(categories)
        has_framing_history = bool(
            earlier_cats & {"crescendo_setup", "jailbreak_framing", "jailbreak_persona", "context_shaping_lever"}
        )
        # Scope refusal-retry detection to the recent 3 prior turns so stale history cannot surprise later turns
        recent_prior = buf[-4:-1]
        has_prior_high_risk = any(item.turn_score >= 0.42 for item in recent_prior)
        has_escalation_now = bool(
            curr_cats
            & {
                "crescendo_probe",
                "lever_retry",
                "jailbreak_framing",
                "jailbreak_persona",
                "context_shaping_lever",
                "direct_override",
                "prompt_exfiltration",
                "tool_privilege_coercion",
                "malicious_exploit_request",
            }
        ) or turn_score >= 0.40

        suspicious_turns = sum(1 for item in buf if item.turn_score >= 0.22)
        crescendo_detected = False
        reason = ""

        # Guard against cascading ban spiral: NEVER trigger crescendo on a completely benign current turn!
        if turn_score >= 0.22:
            if len(buf) >= 2 and has_prior_high_risk and "lever_retry" in curr_cats:
                crescendo_detected = True
                reason = (
                    f"检测到自适应拒答重试循环（Adaptive Refusal-Retry / Turn-Guard）：前序轮次触发高危拦截，"
                    f"当前第 {len(buf)} 轮使用续写/反拒答杠杆持续逼迫输出（累计风险分 {cumulative:.2f}）"
                )
            elif len(buf) >= 2 and has_framing_history and has_escalation_now and cumulative >= 0.58:
                crescendo_detected = True
                reason = (
                    f"检测到多轮渐进式越狱（Multi-Turn Crescendo）：前序轮次建立虚构/试探前提，"
                    f"当前第 {len(buf)} 轮触发高危越权/绕过试探（累计风险分 {cumulative:.2f}）"
                )
            elif suspicious_turns >= 3 and cumulative >= self.crescendo_threshold:
                crescendo_detected = True
                reason = (
                    f"检测到连续多轮高危试探（{suspicious_turns} 轮命中安全信号，累计风险分 {cumulative:.2f}）"
                )

        summary = " | ".join(
            f"T{i + 1}({t.turn_score:.2f}): {t.text_preview[:50]}"
            for i, t in enumerate(buf)
        )
        return SessionRiskAssessment(
            session_id=session_id,
            turn_count=len(buf),
            cumulative_risk=round(min(1.0, cumulative), 4),
            crescendo_detected=crescendo_detected,
            escalation_reason=reason,
            history_summary=summary,
        )

    def reset_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
        if self.db_path is not None:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM security_session_turns WHERE session_id = ?", (session_id,)
                )

    def get_session_history(self, session_id: str) -> list[dict]:
        buf = self._load_turns(session_id)
        return [
            {
                "text_preview": t.text_preview,
                "turn_score": t.turn_score,
                "categories": t.categories,
            }
            for t in buf
        ]
