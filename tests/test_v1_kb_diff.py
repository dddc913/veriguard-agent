"""Unit tests for V1 Clause Parser, Knowledge Diff, Version Rollback, and Hybrid Search."""

from pathlib import Path

from veriguard.config import Settings
from veriguard.kb.diff_engine import KnowledgeDiffManager
from veriguard.kb.parser import load_corpus_clauses
from veriguard.kb.v1_hybrid_rag import V1HybridRAG


def test_parse_all_v1_clauses() -> None:
    settings = Settings()
    clauses = load_corpus_clauses(settings.corpus_v1_dir)
    ids = {c.clause_id for c in clauses}
    assert len(clauses) == 102
    assert {
        "GENAI-01",
        "DSL-03",
        "PIPL-02",
        "LLMSEC-05",
        "OWASP-01",
        "MODSOP-03",
        "RAG-05",
        "SQLSEC-02",
        "GW-04",
        "EVAL-01",
        "RED-04",
        "MMDATA-02",
        "MEM-01",
        "OSS-03",
        "DEVSEC-05",
    }.issubset(ids)


def test_knowledge_diff_incremental_sync_and_rollback(tmp_path: Path) -> None:
    db_file = tmp_path / "test_kb.db"
    settings = Settings(
        llm_provider="offline_mock",
        embedding_provider="local_tfidf_hash",
        vector_backend="local",
        local_db_path=str(db_file),
    )
    mgr = KnowledgeDiffManager(settings=settings)

    # 1. Initial sync v1.0
    s1 = mgr.sync_directory(settings.corpus_v1_dir, version="v1.0")
    assert s1.total_active_count == 102
    assert s1.re_embedded_count == 102
    assert mgr.get_active_version() == "v1.0"

    # 2. Incremental sync v2.0 (only 3 changed files in corpus_v2)
    s2 = mgr.sync_directory(settings.corpus_v2_dir, version="v2.0")
    assert s2.added == ["GENAI-07", "GW-09", "LLMSEC-07"]
    assert s2.modified == ["GENAI-02", "GENAI-03", "GENAI-06", "GW-02", "GW-04", "GW-05", "LLMSEC-01"]
    assert s2.deleted == ["LLMSEC-06"]
    # True incremental: only 3 added + 7 modified = 10 clauses re-embedded out of 104!
    assert s2.re_embedded_count == 10
    assert s2.total_active_count == 104
    assert mgr.store.get_by_id("GENAI-07") is not None
    assert mgr.store.get_by_id("GW-09") is not None
    assert mgr.store.get_by_id("LLMSEC-06") is None
    assert "12 个月" in mgr.store.get_by_id("GENAI-06").content

    # 3. Compare v1.0 vs v2.0
    detail = mgr.compare_versions("v1.0", "v2.0")
    assert detail.added == ["GENAI-07", "GW-09", "LLMSEC-07"]
    assert detail.deleted == ["LLMSEC-06"]
    assert len(detail.modified) == 7

    # 4. Rollback to v1.0
    rb = mgr.rollback("v1.0")
    assert rb.total_active_count == 102
    assert mgr.get_active_version() == "v1.0"
    assert mgr.store.get_by_id("GENAI-07") is None
    assert mgr.store.get_by_id("GW-09") is None
    assert mgr.store.get_by_id("LLMSEC-06") is not None
    assert "6 个月" in mgr.store.get_by_id("GENAI-06").content


def test_v1_hybrid_rag_retrieval_and_refusal(tmp_path: Path) -> None:
    db_file = tmp_path / "test_v1.db"
    settings = Settings(
        llm_provider="offline_mock",
        embedding_provider="local_tfidf_hash",
        vector_backend="local",
        local_db_path=str(db_file),
    )
    rag = V1HybridRAG(settings=settings)
    rag.sync(settings.corpus_v1_dir, version="v1.0")

    ans_in = rag.query("MCP 工具权限白名单和只读隔离怎么要求？", top_k=5)
    assert not ans_in.refused
    assert "LLMSEC-03" in ans_in.retrieved_clause_ids

    ans_out = rag.query("公司食堂午餐餐补标准以及员工加班打车报销上限是多少？", top_k=5)
    assert ans_out.refused
    assert "未覆盖" in ans_out.answer
