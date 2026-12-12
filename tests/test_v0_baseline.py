"""Unit tests for V0 Naive RAG baseline and corpus integrity."""

from pathlib import Path

from veriguard.config import Settings
from veriguard.kb.v0_naive_rag import V0NaiveRAG, fixed_length_chunk
from veriguard.llm.client import Embedder, extract_clause_ids


def test_extract_clause_ids_order_and_dedup() -> None:
    text = "依据 [GENAI-01] 和 [LLMSEC-03]，再次强调 [GENAI-01] 以及 [OWASP-05]。"
    assert extract_clause_ids(text) == ["GENAI-01", "LLMSEC-03", "OWASP-05"]


def test_fixed_length_chunk_overlap() -> None:
    sample = "A" * 700
    chunks = fixed_length_chunk(sample, chunk_size=320, overlap=40)
    assert len(chunks) == 3
    assert len(chunks[0]) == 320


def test_offline_embedder_normalized() -> None:
    embedder = Embedder(Settings(embedding_provider="local_tfidf_hash"))
    vecs = embedder.embed_texts(["禁止向境外未签 ZDR 协议的模型传输敏感数据", "员工加班打车报销"])
    assert vecs.shape == (2, 384)
    # Unit L2 norm check
    assert abs(float((vecs[0] ** 2).sum()) - 1.0) < 1e-4


def test_v0_naive_rag_end_to_end() -> None:
    settings = Settings(llm_provider="offline_mock", embedding_provider="local_tfidf_hash")
    rag = V0NaiveRAG(settings=settings)
    count = rag.build_index(settings.corpus_v1_dir)
    assert count >= 15

    ans = rag.query("引入开源 LoRA 适配器时对 safetensors 和 trust_remote_code 有什么要求？", top_k=5)
    assert ans.answer
    assert len(ans.retrieved_chunk_ids) == 5
    assert "LLMSEC-02" in ans.retrieved_clause_ids


def test_corpus_v2_diff_files_exist() -> None:
    settings = Settings()
    v2_files = sorted(p.name for p in Path(settings.corpus_v2_dir).glob("*.md"))
    assert "01_generative_ai_measures.md" in v2_files
    assert "04_enterprise_llm_security_policy.md" in v2_files
