"""Knowledge Diff Engine & Version Snapshot Rollback Manager.

Detects ADDED / MODIFIED / DELETED / UNCHANGED clauses via content hash so incremental sync
only re-embeds changed clauses and supports atomic rollback to any historical KB snapshot.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from veriguard.config import Settings, get_settings
from veriguard.kb.hybrid_store import VectorStoreProtocol, create_vector_store
from veriguard.kb.parser import ClauseRecord, load_corpus_clauses
from veriguard.llm.client import Embedder


class DiffSummary(BaseModel):
    version: str
    added: list[str]
    modified: list[str]
    deleted: list[str]
    unchanged: list[str]
    re_embedded_count: int
    total_active_count: int
    elapsed_ms: float


class VersionDiffDetail(BaseModel):
    old_version: str
    new_version: str
    added: list[str]
    deleted: list[str]
    modified: list[dict[str, str]]


class KnowledgeDiffManager:
    """Manages versioned clause ingestion, incremental diffing, and snapshot rollback."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: VectorStoreProtocol | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = Path(self.settings.local_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder(self.settings)
        self.store = store or create_vector_store(self.settings, self.embedder)
        self._init_metadata_tables()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA journal_mode = WAL")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_metadata_tables(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kb_versions (
                    version TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    note TEXT NOT NULL,
                    diff_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kb_snapshots (
                    version TEXT NOT NULL,
                    clause_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (version, clause_id)
                );
                CREATE TABLE IF NOT EXISTS kb_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def get_active_version(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM kb_state WHERE key = 'active_version'"
            ).fetchone()
        return row["value"] if row else None

    def list_versions(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT version, created_at, note, diff_json FROM kb_versions ORDER BY created_at"
            ).fetchall()
        return [
            {
                "version": r["version"],
                "created_at": r["created_at"],
                "note": r["note"],
                "diff": json.loads(r["diff_json"]),
            }
            for r in rows
        ]

    def sync_directory(
        self,
        corpus_dir: Path,
        version: str,
        note: str = "",
        merge_by_source_file: bool = True,
    ) -> DiffSummary:
        """Incrementally sync markdown docs in corpus_dir into the active KB & store snapshot.

        When merge_by_source_file=True (default), files not present in corpus_dir remain intact
        so partial update directories like corpus_v2/ cleanly patch only the updated policy files.
        """
        t0 = time.perf_counter()
        incoming_list = load_corpus_clauses(corpus_dir)
        updated_files = {c.source_file for c in incoming_list}

        current_map = {c.clause_id: c for c in self.store.list_all()}
        target_map: dict[str, ClauseRecord] = {}

        if merge_by_source_file:
            # Keep clauses from untouched source files; replace clauses for files present in corpus_dir
            for cid, clause in current_map.items():
                if clause.source_file not in updated_files:
                    target_map[cid] = clause
        for clause in incoming_list:
            target_map[clause.clause_id] = clause

        return self._apply_target_state(
            current_map=current_map,
            target_map=target_map,
            version=version,
            note=note or f"sync from {corpus_dir.name}",
            t0=t0,
        )

    def rollback(self, target_version: str) -> DiffSummary:
        """Atomically restore the knowledge base to a historical snapshot version."""
        t0 = time.perf_counter()
        target_map = self._load_snapshot(target_version)
        if not target_map:
            raise ValueError(f"Snapshot version '{target_version}' not found")

        current_map = {c.clause_id: c for c in self.store.list_all()}
        return self._apply_target_state(
            current_map=current_map,
            target_map=target_map,
            version=target_version,
            note=f"rollback to {target_version}",
            t0=t0,
            save_snapshot=False,
        )

    def compare_versions(self, old_version: str, new_version: str) -> VersionDiffDetail:
        old_map = self._load_snapshot(old_version)
        new_map = self._load_snapshot(new_version)
        if not old_map or not new_map:
            raise ValueError(f"Cannot compare versions: old={old_version}, new={new_version}")

        added = sorted(set(new_map) - set(old_map))
        deleted = sorted(set(old_map) - set(new_map))
        modified: list[dict[str, str]] = []
        for cid in sorted(set(old_map) & set(new_map)):
            if old_map[cid].content_hash != new_map[cid].content_hash:
                modified.append(
                    {
                        "clause_id": cid,
                        "title": new_map[cid].title,
                        "old_content": old_map[cid].content,
                        "new_content": new_map[cid].content,
                    }
                )
        return VersionDiffDetail(
            old_version=old_version,
            new_version=new_version,
            added=added,
            deleted=deleted,
            modified=modified,
        )

    def _load_snapshot(self, version: str) -> dict[str, ClauseRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT clause_id, payload_json FROM kb_snapshots WHERE version = ?",
                (version,),
            ).fetchall()
        return {
            r["clause_id"]: ClauseRecord.model_validate_json(r["payload_json"]) for r in rows
        }

    def _apply_target_state(
        self,
        current_map: dict[str, ClauseRecord],
        target_map: dict[str, ClauseRecord],
        version: str,
        note: str,
        t0: float,
        save_snapshot: bool = True,
    ) -> DiffSummary:
        added_ids = sorted(set(target_map) - set(current_map))
        deleted_ids = sorted(set(current_map) - set(target_map))
        modified_ids: list[str] = []
        unchanged_ids: list[str] = []

        for cid in sorted(set(current_map) & set(target_map)):
            if current_map[cid].content_hash != target_map[cid].content_hash:
                modified_ids.append(cid)
            else:
                unchanged_ids.append(cid)

        # Only embed added + modified clauses (true incremental indexing!)
        to_upsert = [target_map[cid] for cid in added_ids + modified_ids]
        if to_upsert:
            vecs = self.embedder.embed_texts([c.full_text for c in to_upsert])
            self.store.upsert(to_upsert, vecs)
        if deleted_ids:
            self.store.delete(deleted_ids)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        summary = DiffSummary(
            version=version,
            added=added_ids,
            modified=modified_ids,
            deleted=deleted_ids,
            unchanged=unchanged_ids,
            re_embedded_count=len(to_upsert),
            total_active_count=len(target_map),
            elapsed_ms=elapsed_ms,
        )

        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            if save_snapshot:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO kb_versions (version, created_at, note, diff_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (version, now_iso, note, summary.model_dump_json()),
                )
                conn.execute("DELETE FROM kb_snapshots WHERE version = ?", (version,))
                for cid, clause in target_map.items():
                    conn.execute(
                        "INSERT INTO kb_snapshots (version, clause_id, payload_json) VALUES (?, ?, ?)",
                        (version, cid, clause.model_dump_json()),
                    )
            conn.execute(
                "INSERT OR REPLACE INTO kb_state (key, value) VALUES ('active_version', ?)",
                (version,),
            )

        return summary
