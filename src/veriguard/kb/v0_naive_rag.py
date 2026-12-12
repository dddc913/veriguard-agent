"""V0 Naive RAG Baseline: fixed-length character chunking + single dense retrieval + unguarded generation.

Intentionally serves as the reproducible V0 benchmark baseline so that V1 (Clause-aware Hybrid RAG + Rerank)
and V2 (LangGraph + MCP + Deterministic Validation + Model Routing) improvements are measured honestly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from veriguard.config import Settings, get_settings
from veriguard.llm.client import Embedder, LLMClient, extract_clause_ids


@dataclass
class NaiveChunk:
    chunk_id: str
    source_file: str
    text: str
    clause_ids: list[str]


class V0Answer(BaseModel):
    query: str
    answer: str
    cited_clauses: list[str]
    retrieved_chunk_ids: list[str]
    retrieved_clause_ids: list[str]
    top_scores: list[float]
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


V0_SYSTEM_PROMPT = (
    "你是企业合规与信息安全问答助手。请根据给定的参考文档片段回答用户问题，"
    "并在回答中尽量标注引用的条款编号（如 [GENAI-01]）。"
)


def fixed_length_chunk(text: str, chunk_size: int = 320, overlap: int = 40) -> list[str]:
    """Naive fixed-window character splitter (intentionally unaware of clause headings)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


class V0NaiveRAG:
    """Minimal naive dense RAG baseline."""

    def __init__(
        self,
        settings: Settings | None = None,
        chunk_size: int = 320,
        overlap: int = 40,
    ) -> None:
        self.settings = settings or get_settings()
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedder = Embedder(self.settings)
        self.llm = LLMClient(self.settings)
        self.chunks: list[NaiveChunk] = []
        self.embeddings: np.ndarray = np.zeros((0, self.settings.local_embedding_dim), dtype=np.float32)

    def build_index(self, corpus_dir: Path) -> int:
        md_files = sorted(corpus_dir.glob("*.md"))
        chunks: list[NaiveChunk] = []
        for path in md_files:
            content = path.read_text(encoding="utf-8")
            for idx, piece in enumerate(
                fixed_length_chunk(content, chunk_size=self.chunk_size, overlap=self.overlap)
            ):
                chunks.append(
                    NaiveChunk(
                        chunk_id=f"{path.stem}::chunk_{idx}",
                        source_file=path.name,
                        text=piece,
                        clause_ids=extract_clause_ids(piece),
                    )
                )
        self.chunks = chunks
        self.embeddings = self.embedder.embed_texts([c.text for c in chunks])
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[NaiveChunk, float]]:
        if not self.chunks:
            return []
        q_vec = self.embedder.embed_query(query)
        scores = self.embeddings @ q_vec
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores)[:k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in top_indices]

    def query(self, question: str, top_k: int = 5) -> V0Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question, top_k=top_k)

        context_parts: list[str] = []
        retrieved_clauses: list[str] = []
        seen: set[str] = set()
        for rank, (chunk, score) in enumerate(hits, start=1):
            context_parts.append(f"--- 片段 {rank} ({chunk.source_file}, score={score:.3f}) ---\n{chunk.text}")
            for cid in chunk.clause_ids:
                if cid not in seen:
                    seen.add(cid)
                    retrieved_clauses.append(cid)

        user_prompt = f"用户问题：{question}\n\n参考文档片段：\n" + "\n\n".join(context_parts)
        llm_resp = self.llm.chat(
            system_prompt=V0_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tier="small",
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        return V0Answer(
            query=question,
            answer=llm_resp.content,
            cited_clauses=extract_clause_ids(llm_resp.content),
            retrieved_chunk_ids=[c.chunk_id for c, _ in hits],
            retrieved_clause_ids=retrieved_clauses,
            top_scores=[round(s, 4) for _, s in hits],
            model=llm_resp.model,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            latency_ms=round(total_ms, 2),
        )
