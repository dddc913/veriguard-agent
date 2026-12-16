"""Multi-page PDF & Complex Table Parser with Cross-Chunk Header Inheritance ([RAG-02]).

Handles real-world messy enterprise PDFs:
- Extracts structured tables via pdfplumber and formats them as Markdown tables
- Splits large or multi-page tables while automatically inheriting table column headers on every chunk
- Parses clause headings ([CODE-XX] / 第X条) cleanly into ClauseRecord objects compatible with KnowledgeDiffManager
"""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber

from veriguard.kb.parser import ClauseRecord, _make_doc_prefix, compute_clause_hash

CLAUSE_INLINE_RE = re.compile(
    r"\[((?=[^\]\s]*\d)[A-Z][A-Z0-9]{1,15}(?:-[A-Z0-9]{1,12}){1,3})\]\s*([^\n]+)"
)


def _clean_cell(val: str | None) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip().replace("|", "\\|")


def format_table_chunks(
    table: list[list[str | None]],
    max_data_rows: int = 8,
) -> list[str]:
    """Convert raw pdfplumber table into Markdown chunks with automatic header inheritance."""
    cleaned = [[_clean_cell(cell) for cell in row] for row in table if row and any(_clean_cell(c) for c in row)]
    if len(cleaned) < 2:
        return []

    header = cleaned[0]
    col_count = len(header)
    sep = ["---"] * col_count
    header_md = "| " + " | ".join(header) + " |\n| " + " | ".join(sep) + " |"

    data_rows = cleaned[1:]
    chunks: list[str] = []
    for start in range(0, len(data_rows), max_data_rows):
        slice_rows = data_rows[start : start + max_data_rows]
        body_lines = []
        for row in slice_rows:
            padded = (row + [""] * col_count)[:col_count]
            body_lines.append("| " + " | ".join(padded) + " |")
        chunks.append(header_md + "\n" + "\n".join(body_lines))
    return chunks


def parse_pdf_clauses(path: Path, max_table_rows: int = 8) -> list[ClauseRecord]:
    """Extract clause blocks and header-inherited Markdown tables from a multi-page PDF."""
    records: list[ClauseRecord] = []
    full_text_pages: list[str] = []
    table_chunks_all: list[tuple[int, str]] = []

    with pdfplumber.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            # Strip simple numeric page footers like "- 1 -" or "Page 1"
            lines = [
                ln.strip()
                for ln in text.splitlines()
                if ln.strip() and not re.match(r"^(-\s*\d+\s*-|第\s*\d+\s*页|Page\s*\d+)$", ln.strip(), re.I)
            ]
            full_text_pages.append("\n".join(lines))

            tables = page.extract_tables() or []
            for tbl in tables:
                for md_tbl in format_table_chunks(tbl, max_data_rows=max_table_rows):
                    table_chunks_all.append((page_num, md_tbl))

    combined_text = "\n".join(full_text_pages)
    doc_title = full_text_pages[0].splitlines()[0][:60] if full_text_pages and full_text_pages[0] else path.stem

    # 1. Extract explicit [CODE-XX] clauses across page boundaries
    matches = list(CLAUSE_INLINE_RE.finditer(combined_text))
    for idx, m in enumerate(matches):
        cid = m.group(1).strip()
        title = m.group(2).strip()
        body_start = m.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(combined_text)
        body = combined_text[body_start:body_end].strip()
        if not body:
            continue
        records.append(
            ClauseRecord(
                clause_id=cid,
                title=title,
                doc_title=doc_title,
                chapter="PDF 正文条款",
                source_file=path.name,
                content=body,
                content_hash=compute_clause_hash(title, body),
            )
        )

    # 1b. Universal BYOD fallback when arbitrary PDFs lack explicit [CODE-XX] markers
    prefix = _make_doc_prefix(path, fallback="PDF")[:7]
    if not records and combined_text.strip():
        article_re = re.compile(r"(?m)^(第[一二三四五六七八九十百千0-9]+条|\d+(?:\.\d+)?\s+[^\n]{3,60})")
        art_matches = list(article_re.finditer(combined_text))
        if art_matches:
            for idx, m in enumerate(art_matches, start=1):
                title = m.group(1).strip()[:80]
                b_start = m.end()
                b_end = art_matches[idx].start() if idx < len(art_matches) else len(combined_text)
                body = combined_text[b_start:b_end].strip()
                if len(body) < 12:
                    continue
                cid = f"{prefix}-{idx:02d}"
                records.append(
                    ClauseRecord(
                        clause_id=cid,
                        title=title,
                        doc_title=doc_title,
                        chapter="PDF 自动切分条款",
                        source_file=path.name,
                        content=body,
                        content_hash=compute_clause_hash(title, body),
                    )
                )
        else:
            for page_idx, page_txt in enumerate(full_text_pages, start=1):
                if len(page_txt.strip()) < 20:
                    continue
                cid = f"{prefix}P-{page_idx:02d}"
                title = f"{doc_title} 第 {page_idx} 页"
                records.append(
                    ClauseRecord(
                        clause_id=cid,
                        title=title,
                        doc_title=doc_title,
                        chapter=f"PDF 第 {page_idx} 页",
                        source_file=path.name,
                        content=page_txt.strip(),
                        content_hash=compute_clause_hash(title, page_txt.strip()),
                    )
                )

    # 2. Emit extracted Markdown tables as dedicated header-inherited clause records
    for tbl_idx, (page_num, md_tbl) in enumerate(table_chunks_all, start=1):
        cid = f"{prefix}T-{tbl_idx:02d}"
        title = f"{doc_title} 附录表格（第 {page_num} 页片段 {tbl_idx}）"
        records.append(
            ClauseRecord(
                clause_id=cid,
                title=title,
                doc_title=doc_title,
                chapter=f"PDF 表格第 {page_num} 页",
                source_file=path.name,
                content=md_tbl,
                content_hash=compute_clause_hash(title, md_tbl),
            )
        )

    return records
