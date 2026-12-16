"""Tests for clause parsing, PDF table inheritance, Knowledge Diff, Hybrid RAG, and Milvus RRF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tests.conftest import make_offline_settings
from veriguard.config import PROJECT_ROOT, Settings
from veriguard.kb.diff_engine import KnowledgeDiffManager
from veriguard.kb.hybrid_store import MilvusHybridStore, Reranker
from veriguard.kb.parser import ClauseRecord, load_corpus_clauses, parse_markdown_clauses
from veriguard.kb.pdf_parser import format_table_chunks, parse_pdf_clauses
from veriguard.kb.v0_naive_rag import V0NaiveRAG, fixed_length_chunk
from veriguard.kb.v1_hybrid_rag import V1HybridRAG
from veriguard.llm.client import Embedder, extract_clause_ids


def test_extract_clause_ids_preserves_order_and_deduplicates() -> None:
    text = "依据 [GENAI-01] 和 [LLMSEC-03]，再次强调 [GENAI-01] 以及 [OWASP-05]。"
    assert extract_clause_ids(text) == ["GENAI-01", "LLMSEC-03", "OWASP-05"]


def test_fixed_length_chunk_overlap() -> None:
    chunks = fixed_length_chunk("A" * 700, chunk_size=320, overlap=40)
    assert len(chunks) == 3
    assert len(chunks[0]) == 320


def test_offline_embedder_produces_unit_normalized_vectors() -> None:
    embedder = Embedder(Settings(embedding_provider="local_tfidf_hash"))
    vecs = embedder.embed_texts(["禁止向境外未签 ZDR 协议的模型传输敏感数据", "员工加班打车报销"])
    assert vecs.shape == (2, 384)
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


def test_parse_v1_corpus_clauses_and_v2_files_present() -> None:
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

    v2_files = sorted(p.name for p in Path(settings.corpus_v2_dir).glob("*.md"))
    assert "01_generative_ai_measures.md" in v2_files
    assert "04_enterprise_llm_security_policy.md" in v2_files


def test_byod_generic_markdown_parser_without_bracket_ids(tmp_path: Path) -> None:
    byod_md = tmp_path / "acme_security_handbook.md"
    byod_md.write_text(
        "# Acme AI Security Handbook\n\n"
        "## Tool Isolation\n"
        "Agents must follow least privilege and read-write separation.\n\n"
        "## Database Access\n"
        "All NL2SQL queries must pass read-only SQL AST validation via sqlglot.\n\n"
        "## Secret & PII Redaction\n"
        "All API keys and customer PII must be redacted automatically.\n",
        encoding="utf-8",
    )
    clauses = parse_markdown_clauses(byod_md)
    assert len(clauses) == 3
    assert all(c.clause_id.startswith("ACMESECU-") for c in clauses)


def test_pdf_table_header_inheritance_across_chunks() -> None:
    raw_table = [["Metric", "Threshold", "Owner"]] + [[f"M-{i}", f"<= {i}ms", "SecOps"] for i in range(1, 13)]
    chunks = format_table_chunks(raw_table, max_data_rows=5)
    assert len(chunks) == 3
    for chunk in chunks:
        assert "| Metric | Threshold | Owner |" in chunk
        assert "| --- | --- | --- |" in chunk


def test_pdf_parser_extracts_clauses_and_multipage_tables() -> None:
    pdf_path = PROJECT_ROOT / "data" / "pdfs" / "16_vendor_sla_matrix.pdf"
    assert pdf_path.exists(), f"Missing committed PDF fixture: {pdf_path}"
    records = parse_pdf_clauses(pdf_path, max_table_rows=6)
    ids = {r.clause_id for r in records}
    assert "SLA-01" in ids
    assert "SLA-02" in ids
    table_records = [r for r in records if "T-" in r.clause_id]
    assert len(table_records) >= 2
    for rec in table_records:
        assert "| Metric ID | Control Domain | Target Threshold | Audit Frequency |" in rec.content


def test_knowledge_diff_incremental_sync_compare_and_rollback(tmp_path: Path) -> None:
    settings = make_offline_settings(tmp_path, db_name="kb_diff.db")
    mgr = KnowledgeDiffManager(settings=settings)

    s1 = mgr.sync_directory(settings.corpus_v1_dir, version="v1.0")
    assert s1.total_active_count == 102
    assert s1.re_embedded_count == 102
    assert mgr.get_active_version() == "v1.0"

    s2 = mgr.sync_directory(settings.corpus_v2_dir, version="v2.0")
    assert s2.added == ["GENAI-07", "GW-09", "LLMSEC-07"]
    assert s2.modified == ["GENAI-02", "GENAI-03", "GENAI-06", "GW-02", "GW-04", "GW-05", "LLMSEC-01"]
    assert s2.deleted == ["LLMSEC-06"]
    assert s2.re_embedded_count == 10
    assert s2.total_active_count == 104
    assert mgr.store.get_by_id("GENAI-07") is not None
    assert mgr.store.get_by_id("GW-09") is not None
    assert mgr.store.get_by_id("LLMSEC-06") is None
    genai06_v2 = mgr.store.get_by_id("GENAI-06")
    assert genai06_v2 is not None and "12 个月" in genai06_v2.content

    detail = mgr.compare_versions("v1.0", "v2.0")
    assert detail.added == ["GENAI-07", "GW-09", "LLMSEC-07"]
    assert detail.deleted == ["LLMSEC-06"]
    assert len(detail.modified) == 7

    rb = mgr.rollback("v1.0")
    assert rb.total_active_count == 102
    assert mgr.get_active_version() == "v1.0"
    assert mgr.store.get_by_id("GENAI-07") is None
    assert mgr.store.get_by_id("GW-09") is None
    assert mgr.store.get_by_id("LLMSEC-06") is not None
    genai06_v1 = mgr.store.get_by_id("GENAI-06")
    assert genai06_v1 is not None and "6 个月" in genai06_v1.content


def test_hybrid_rag_retrieval_and_out_of_domain_refusal(tmp_path: Path) -> None:
    settings = make_offline_settings(tmp_path, db_name="hybrid_rag.db")
    rag = V1HybridRAG(settings=settings)
    rag.sync(settings.corpus_v1_dir, version="v1.0")

    ans_in = rag.query("MCP 工具权限白名单和只读隔离怎么要求？", top_k=5)
    assert not ans_in.refused
    assert "LLMSEC-03" in ans_in.retrieved_clause_ids

    ans_out = rag.query("公司食堂午餐餐补标准以及员工加班打车报销上限是多少？", top_k=5)
    assert ans_out.refused
    assert "未覆盖" in ans_out.answer


def test_milvus_hybrid_store_fuses_dense_and_bm25_via_rrf(tmp_path: Path) -> None:
    clauses = [
        ClauseRecord(
            clause_id="DOC-01",
            source_file="doc.md",
            doc_title="Security Policy",
            chapter="1. Governance",
            title="General Overview",
            content="Broad cloud governance overview without specific token terms.",
            content_hash="h1",
        ),
        ClauseRecord(
            clause_id="DOC-02",
            source_file="doc.md",
            doc_title="Security Policy",
            chapter="2. SQL Security",
            title="SQLGlot AST Validation",
            content="All NL2SQL tools must enforce sqlglot read-only AST validation before execution.",
            content_hash="h2",
        ),
        ClauseRecord(
            clause_id="DOC-03",
            source_file="doc.md",
            doc_title="Security Policy",
            chapter="3. Logging",
            title="Audit Validation",
            content="Keep security audit validation logs for at least twelve months.",
            content_hash="h3",
        ),
    ]

    class _FakeMilvusClient:
        def query(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return [{"payload_json": c.model_dump_json()} for c in clauses]

        def search(self, **_kwargs: Any) -> list[list[dict[str, Any]]]:
            # Dense scores put DOC-01 slightly ahead of DOC-02, while BM25 strongly favors DOC-02.
            return [
                [
                    {"id": "DOC-01", "distance": 0.65, "entity": {"payload_json": clauses[0].model_dump_json()}},
                    {"id": "DOC-02", "distance": 0.64, "entity": {"payload_json": clauses[1].model_dump_json()}},
                    {"id": "DOC-03", "distance": 0.20, "entity": {"payload_json": clauses[2].model_dump_json()}},
                ]
            ]

    settings = make_offline_settings(tmp_path, db_name="milvus_fake.db")
    store = MilvusHybridStore.__new__(MilvusHybridStore)
    store.settings = settings
    store.collection = "test_clauses"
    store.rrf_k = 60
    store.client = _FakeMilvusClient()
    store.reranker = Reranker(settings)
    store._bm25_cache = None

    hits = store.hybrid_search("sqlglot AST validation", np.zeros(8, dtype=np.float32), top_k=3, use_rerank=False)
    assert len(hits) == 3
    assert hits[0].clause.clause_id == "DOC-02"
    assert hits[0].sparse_rank == 1
    assert hits[0].sparse_score > 0.0
