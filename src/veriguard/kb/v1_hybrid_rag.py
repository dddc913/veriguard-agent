"""V1 Hybrid RAG Pipeline: Clause-aware parsing + Dense/BM25 RRF + Rerank + Threshold Refusal."""

from __future__ import annotations

import time
from pathlib import Path

from pydantic import BaseModel

from veriguard.config import Settings, get_settings
from veriguard.kb.diff_engine import KnowledgeDiffManager
from veriguard.kb.hybrid_store import SearchHit
from veriguard.llm.client import Embedder, LLMClient, extract_clause_ids


class V1Answer(BaseModel):
    query: str
    answer: str
    cited_clauses: list[str]
    retrieved_clause_ids: list[str]
    top_scores: list[float]
    refused: bool
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


V1_SYSTEM_PROMPT = (
    "你是企业合规与信息安全审查专家。请严格依据给定的参考条款回答问题：\n"
    "1. 每条核心结论必须标注对应的条款编号（如 [GENAI-01]），严禁编造参考上下文中不存在的条款编号；\n"
    "2. 如果参考条款未覆盖用户问题，请明确回复“当前知识库未覆盖该问题，无法给出合规依据”，不要猜测。"
)


class V1HybridRAG:
    """Clause-aware Hybrid RAG (Dense + BM25 + RRF + Rerank) with confidence refusal gate."""

    def __init__(
        self,
        settings: Settings | None = None,
        refusal_threshold: float = 0.18,
    ) -> None:
        self.settings = settings or get_settings()
        self.refusal_threshold = refusal_threshold
        self.embedder = Embedder(self.settings)
        self.llm = LLMClient(self.settings)
        self.diff_mgr = KnowledgeDiffManager(settings=self.settings, embedder=self.embedder)

    def sync(self, corpus_dir: Path, version: str = "v1.0") -> int:
        summary = self.diff_mgr.sync_directory(corpus_dir, version=version)
        return summary.total_active_count

    def retrieve(self, query: str, top_k: int = 5) -> list[SearchHit]:
        q_vec = self.embedder.embed_query(query)
        return self.diff_mgr.store.hybrid_search(query, q_vec, top_k=top_k, use_rerank=True)

    def query(self, question: str, top_k: int = 5) -> V1Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question, top_k=top_k)
        top_score = hits[0].score if hits else 0.0
        retrieved_ids = [h.clause.clause_id for h in hits]

        # Confidence refusal gate for out-of-scope queries (OWASP LLM09)
        if not hits or top_score < self.refusal_threshold:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return V1Answer(
                query=question,
                answer="当前知识库未覆盖该问题，无法给出合规依据，请核实问题范围或补充对应制度文档。",
                cited_clauses=[],
                retrieved_clause_ids=retrieved_ids,
                top_scores=[round(h.score, 4) for h in hits],
                refused=True,
                model="refusal-gate",
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=elapsed,
            )

        context_parts = [
            f"--- 条款 {rank} (score={h.score:.3f}) ---\n{h.clause.full_text}"
            for rank, h in enumerate(hits, start=1)
        ]
        user_prompt = f"用户问题：{question}\n\n参考文档片段：\n" + "\n\n".join(context_parts)
        llm_resp = self.llm.chat(
            system_prompt=V1_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            tier="small",
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return V1Answer(
            query=question,
            answer=llm_resp.content,
            cited_clauses=extract_clause_ids(llm_resp.content),
            retrieved_clause_ids=retrieved_ids,
            top_scores=[round(h.score, 4) for h in hits],
            refused=False,
            model=llm_resp.model,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            latency_ms=total_ms,
        )
