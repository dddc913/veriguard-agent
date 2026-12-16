"""Hybrid Dense + Sparse (BM25) Vector Store with RRF Fusion, Rerank, and Milvus Adapter."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from veriguard.config import Settings, get_settings
from veriguard.kb.parser import ClauseRecord
from veriguard.llm.client import Embedder

logger = logging.getLogger(__name__)
_RERANKER_CACHE: dict[str, Any] = {}


@dataclass
class SearchHit:
    clause: ClauseRecord
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float | None = None


def tokenize_bm25(text: str) -> list[str]:
    """Mixed Chinese bigram + English/alphanumeric tokenizer for BM25 & lexical rerank."""
    low = text.lower()
    words = re.findall(r"[a-z0-9_\-]+", low)
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", low)
    tokens: list[str] = list(words)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


class Reranker:
    """Supports FastEmbed neural Cross-Encoder (bge-reranker-v2-m3-int8), API rerank, or local lexical scorer."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._cross_encoder: Any = None
        if self.settings.rerank_provider == "fastembed":
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            if self.settings.hf_endpoint and not os.environ.get("HF_ENDPOINT"):
                os.environ["HF_ENDPOINT"] = self.settings.hf_endpoint
            model_name = self.settings.rerank_model
            if model_name not in _RERANKER_CACHE:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                _RERANKER_CACHE[model_name] = TextCrossEncoder(model_name=model_name)
            self._cross_encoder = _RERANKER_CACHE[model_name]

    def rerank(self, query: str, hits: list[SearchHit], top_k: int = 5) -> list[SearchHit]:
        if not hits:
            return []

        if self.settings.rerank_provider == "fastembed" and self._cross_encoder is not None:
            return self._fastembed_rerank(query, hits, top_k=top_k)

        if self.settings.rerank_provider == "openai_compatible":
            api_key = self.settings.embedding_api_key or self.settings.llm_api_key
            if api_key and api_key != "your_api_key_here":
                try:
                    return self._api_rerank(query, hits, top_k=top_k, api_key=api_key)
                except Exception as exc:
                    logger.warning("API rerank failed, falling back to local lexical reranker: %s", exc)

        return self._local_rerank(query, hits, top_k=top_k)

    def _fastembed_rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        docs = [h.clause.full_text for h in hits]
        raw_logits = list(self._cross_encoder.rerank(query, docs))
        rescored: list[SearchHit] = []
        for hit, logit in zip(hits, raw_logits, strict=True):
            # Sigmoid maps Cross-Encoder logits to calibrated [0, 1] relevance probability
            val = float(logit)
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, val))))
            rescored.append(
                SearchHit(
                    clause=hit.clause,
                    score=round(prob, 4),
                    dense_rank=hit.dense_rank,
                    sparse_rank=hit.sparse_rank,
                    dense_score=hit.dense_score,
                    sparse_score=hit.sparse_score,
                    rerank_score=round(prob, 4),
                )
            )
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]

    def _api_rerank(
        self, query: str, hits: list[SearchHit], top_k: int, api_key: str
    ) -> list[SearchHit]:
        import time

        url = self.settings.embedding_base_url.rstrip("/") + "/rerank"
        payload = {
            "model": self.settings.rerank_model,
            "query": query,
            "documents": [h.clause.full_text for h in hits],
            "top_n": min(top_k, len(hits)),
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        data: dict = {}
        with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
            for attempt in range(3):
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code == 429 and attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
        reranked: list[SearchHit] = []
        for item in data.get("results", []):
            idx = int(item["index"])
            rel = float(item["relevance_score"])
            hit = hits[idx]
            reranked.append(
                SearchHit(
                    clause=hit.clause,
                    score=rel,
                    dense_rank=hit.dense_rank,
                    sparse_rank=hit.sparse_rank,
                    rerank_score=rel,
                )
            )
        return reranked[:top_k]

    @staticmethod
    def _local_rerank(query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Calibrated absolute relevance scorer (preserves raw dense/BM25 evidence instead of rank-only RRF)."""
        q_tokens = set(tokenize_bm25(query))
        q_upper = query.upper()
        rescored: list[SearchHit] = []
        for hit in hits:
            d_tokens = set(tokenize_bm25(hit.clause.full_text))
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            # Scale raw cosine & BM25 into bounded [0, 1] evidence signals so OOD queries score low
            dense_ev = max(0.0, min(1.0, hit.dense_score * 1.8))
            bm25_ev = max(0.0, min(1.0, hit.sparse_score / 25.0))
            exact_id_bonus = 0.35 if hit.clause.clause_id in q_upper else 0.0
            combined = 0.45 * dense_ev + 0.35 * bm25_ev + 0.20 * overlap + exact_id_bonus
            rescored.append(
                SearchHit(
                    clause=hit.clause,
                    score=round(min(1.0, combined), 4),
                    dense_rank=hit.dense_rank,
                    sparse_rank=hit.sparse_rank,
                    dense_score=hit.dense_score,
                    sparse_score=hit.sparse_score,
                    rerank_score=round(min(1.0, combined), 4),
                )
            )
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]


class VectorStoreProtocol(Protocol):
    def upsert(self, clauses: list[ClauseRecord], embeddings: np.ndarray) -> None: ...
    def delete(self, clause_ids: list[str]) -> None: ...
    def get_by_id(self, clause_id: str) -> ClauseRecord | None: ...
    def list_all(self) -> list[ClauseRecord]: ...
    def hybrid_search(
        self, query: str, query_vec: np.ndarray, top_k: int = 5, use_rerank: bool = True
    ) -> list[SearchHit]: ...


def fuse_dense_and_bm25_rrf(
    clauses: list[ClauseRecord],
    dense_scores: np.ndarray,
    bm25: BM25Okapi,
    query: str,
    *,
    rrf_k: int = 60,
    candidate_limit: int = 12,
) -> list[SearchHit]:
    """Fuse dense similarity scores and sparse BM25Okapi scores via Reciprocal Rank Fusion (RRF)."""
    if not clauses:
        return []
    dense_order = np.argsort(-dense_scores)
    dense_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(dense_order)}

    q_tokens = tokenize_bm25(query)
    sparse_scores = bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(clauses))
    sparse_order = np.argsort(-sparse_scores)
    sparse_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(sparse_order)}

    rrf_hits: list[SearchHit] = []
    for idx, clause in enumerate(clauses):
        d_rank = dense_rank_map[idx]
        s_rank = sparse_rank_map[idx]
        rrf_score = (1.0 / (rrf_k + d_rank)) + (1.0 / (rrf_k + s_rank))
        rrf_hits.append(
            SearchHit(
                clause=clause,
                score=round(rrf_score, 6),
                dense_rank=d_rank,
                sparse_rank=s_rank,
                dense_score=float(dense_scores[idx]),
                sparse_score=float(sparse_scores[idx]),
            )
        )
    rrf_hits.sort(key=lambda h: h.score, reverse=True)
    return rrf_hits[: min(len(rrf_hits), candidate_limit)]


class LocalHybridStore:
    """SQLite-persisted Dense + BM25 Hybrid Store with RRF Fusion (Windows zero-Docker backend)."""

    def __init__(
        self,
        db_path: Path,
        settings: Settings | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = settings or get_settings()
        self.rrf_k = rrf_k
        self.reranker = Reranker(self.settings)
        self._cache_lock = threading.RLock()
        self._cache_sig: tuple[int, str] | None = None
        self._cached_clauses: list[ClauseRecord] = []
        self._cached_mat: np.ndarray | None = None
        self._cached_bm25: BM25Okapi | None = None
        self._init_db()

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

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_clauses (
                    clause_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )

    def upsert(self, clauses: list[ClauseRecord], embeddings: np.ndarray) -> None:
        if not clauses:
            return
        with self._connect() as conn:
            for clause, vec in zip(clauses, embeddings, strict=True):
                conn.execute(
                    """
                    INSERT INTO vector_clauses (clause_id, payload_json, embedding_json)
                    VALUES (?, ?, ?)
                    ON CONFLICT(clause_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        embedding_json = excluded.embedding_json
                    """,
                    (
                        clause.clause_id,
                        clause.model_dump_json(),
                        json.dumps(vec.tolist()),
                    ),
                )
        with self._cache_lock:
            self._cache_sig = None

    def delete(self, clause_ids: list[str]) -> None:
        if not clause_ids:
            return
        placeholders = ",".join("?" for _ in clause_ids)
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM vector_clauses WHERE clause_id IN ({placeholders})",
                clause_ids,
            )
        with self._cache_lock:
            self._cache_sig = None

    def get_by_id(self, clause_id: str) -> ClauseRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM vector_clauses WHERE clause_id = ?",
                (clause_id,),
            ).fetchone()
        return ClauseRecord.model_validate_json(row["payload_json"]) if row else None

    def list_all(self) -> list[ClauseRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM vector_clauses ORDER BY clause_id"
            ).fetchall()
        return [ClauseRecord.model_validate_json(r["payload_json"]) for r in rows]

    def _load_cached_index(self) -> tuple[list[ClauseRecord], np.ndarray, BM25Okapi] | None:
        with self._cache_lock:
            with self._connect() as conn:
                sig_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt, COALESCE(GROUP_CONCAT(part), '') AS sig
                    FROM (
                        SELECT clause_id || ':' ||
                               COALESCE(json_extract(payload_json, '$.content_hash'), CAST(LENGTH(payload_json) AS TEXT)) AS part
                        FROM vector_clauses
                        ORDER BY clause_id
                    )
                    """
                ).fetchone()
                sig = (int(sig_row["cnt"]), str(sig_row["sig"]))
                if sig[0] == 0:
                    self._cache_sig = None
                    return None
                if (
                    self._cache_sig == sig
                    and self._cached_mat is not None
                    and self._cached_bm25 is not None
                ):
                    return self._cached_clauses, self._cached_mat, self._cached_bm25

                rows = conn.execute(
                    "SELECT clause_id, payload_json, embedding_json FROM vector_clauses ORDER BY clause_id"
                ).fetchall()

            clauses = [ClauseRecord.model_validate_json(r["payload_json"]) for r in rows]
            mat = np.asarray([json.loads(r["embedding_json"]) for r in rows], dtype=np.float32)
            tokenized_docs = [tokenize_bm25(c.full_text) for c in clauses]
            bm25 = BM25Okapi(tokenized_docs)
            self._cache_sig = sig
            self._cached_clauses = clauses
            self._cached_mat = mat
            self._cached_bm25 = bm25
            return clauses, mat, bm25

    def hybrid_search(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int = 5,
        use_rerank: bool = True,
    ) -> list[SearchHit]:
        loaded = self._load_cached_index()
        if loaded is None:
            return []
        clauses, mat, bm25 = loaded

        dense_scores = mat @ query_vec
        candidates = fuse_dense_and_bm25_rrf(
            clauses,
            dense_scores,
            bm25,
            query,
            rrf_k=self.rrf_k,
            candidate_limit=max(top_k * 3, 12),
        )

        if use_rerank:
            return self.reranker.rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]


class MilvusHybridStore:
    """Milvus Standalone hybrid store: Milvus dense ANN + local BM25Okapi sparse + RRF fusion + Rerank."""

    def __init__(self, settings: Settings, dim: int, rrf_k: int = 60) -> None:
        from pymilvus import MilvusClient

        self.settings = settings
        self.collection = settings.milvus_collection
        self.rrf_k = rrf_k
        self.client = MilvusClient(uri=settings.milvus_uri)
        if not self.client.has_collection(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                dimension=dim,
                id_type="string",
                max_length=64,
                metric_type="COSINE",
            )
        self.reranker = Reranker(settings)
        self._bm25_cache: tuple[list[ClauseRecord], BM25Okapi] | None = None

    def upsert(self, clauses: list[ClauseRecord], embeddings: np.ndarray) -> None:
        if not clauses:
            return
        data = [
            {
                "id": c.clause_id,
                "vector": vec.tolist(),
                "payload_json": c.model_dump_json(),
                "full_text": c.full_text,
            }
            for c, vec in zip(clauses, embeddings, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, data=data)
        self._bm25_cache = None

    def delete(self, clause_ids: list[str]) -> None:
        if clause_ids:
            self.client.delete(collection_name=self.collection, ids=clause_ids)
            self._bm25_cache = None

    def get_by_id(self, clause_id: str) -> ClauseRecord | None:
        res = self.client.get(collection_name=self.collection, ids=[clause_id])
        if not res:
            return None
        return ClauseRecord.model_validate_json(res[0]["payload_json"])

    def list_all(self) -> list[ClauseRecord]:
        res = self.client.query(
            collection_name=self.collection, filter="", output_fields=["payload_json"], limit=5000
        )
        return [ClauseRecord.model_validate_json(r["payload_json"]) for r in res]

    def _get_bm25_index(self) -> tuple[list[ClauseRecord], BM25Okapi]:
        if self._bm25_cache is None:
            clauses = self.list_all()
            tokenized = [tokenize_bm25(c.full_text) for c in clauses]
            self._bm25_cache = (clauses, BM25Okapi(tokenized) if clauses else BM25Okapi([[""]]))
        return self._bm25_cache

    def hybrid_search(
        self,
        query: str,
        query_vec: np.ndarray,
        top_k: int = 5,
        use_rerank: bool = True,
    ) -> list[SearchHit]:
        clauses, bm25 = self._get_bm25_index()
        if not clauses:
            return []
        cand_limit = max(top_k * 3, 12)
        res = self.client.search(
            collection_name=self.collection,
            data=[query_vec.tolist()],
            limit=min(len(clauses), max(cand_limit * 2, 32)),
            output_fields=["payload_json"],
        )
        dense_by_id: dict[str, float] = {}
        for item in res[0] if res else []:
            cid = str(item.get("id") or ClauseRecord.model_validate_json(item["entity"]["payload_json"]).clause_id)
            dense_by_id[cid] = float(item["distance"])

        dense_scores = np.asarray([dense_by_id.get(c.clause_id, -1.0) for c in clauses], dtype=np.float32)
        candidates = fuse_dense_and_bm25_rrf(
            clauses,
            dense_scores,
            bm25,
            query,
            rrf_k=self.rrf_k,
            candidate_limit=cand_limit,
        )
        if use_rerank:
            return self.reranker.rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]


def create_vector_store(settings: Settings | None = None, embedder: Embedder | None = None) -> VectorStoreProtocol:
    cfg = settings or get_settings()
    if cfg.vector_backend == "milvus":
        if cfg.embedding_provider == "local_tfidf_hash":
            dim = cfg.local_embedding_dim
        elif embedder is not None:
            try:
                dim = int(embedder.embed_query("dimension_probe").shape[0])
            except Exception:
                dim = 1024
        else:
            dim = 1024
        return MilvusHybridStore(cfg, dim=dim)
    return LocalHybridStore(db_path=Path(cfg.local_db_path), settings=cfg)
