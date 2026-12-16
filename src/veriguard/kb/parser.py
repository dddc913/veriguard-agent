"""Universal Clause-Aware Markdown & BYOD Document Parser preserving hierarchy and deterministic hashes.

Supports BOTH:
1. Structured compliance Markdown with explicit `### [CODE-XX] Title` markers (exact backwards compatibility)
2. Arbitrary user-supplied (BYOD) Markdown documents using standard headings (`##` / `###`) or paragraphs,
   automatically assigning stable deterministic clause IDs (e.g. `POLICY-01`, `OWASP-02`).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pydantic import BaseModel

CLAUSE_HEADING_RE = re.compile(
    r"^###\s+\[([A-Z0-9]{2,16}(?:-[A-Z0-9]{1,12}){1,3})\]\s+(.+?)\s*$"
)
SUB_HEADING_RE = re.compile(r"^#{2,3}\s+(.+?)\s*$")
CHAPTER_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$")
DOC_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")


class ClauseRecord(BaseModel):
    clause_id: str
    title: str
    doc_title: str
    chapter: str
    source_file: str
    content: str
    content_hash: str

    @property
    def full_text(self) -> str:
        return (
            f"[{self.clause_id}] {self.title}\n"
            f"来源：{self.doc_title} / {self.chapter}\n"
            f"{self.content}"
        )


def compute_clause_hash(title: str, content: str) -> str:
    normalized = re.sub(r"\s+", " ", f"{title.strip()}\n{content.strip()}")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _make_doc_prefix(path: Path, fallback: str = "DOC") -> str:
    letters = re.sub(r"[^A-Za-z0-9]", "", path.stem.upper())
    letters = re.sub(r"^\d+", "", letters)
    if len(letters) >= 2:
        return letters[:8]
    stem_hash = hashlib.sha256(path.stem.encode("utf-8")).hexdigest()[:4].upper()
    return f"{fallback}{stem_hash}"


def _parse_generic_markdown(path: Path, lines: list[str], doc_title: str) -> list[ClauseRecord]:
    """Universal BYOD Markdown splitter for arbitrary documents lacking [CODE-XX] headers."""
    prefix = _make_doc_prefix(path)
    chapter = "正文"
    sections: list[tuple[str, str, list[str]]] = []
    cur_title = ""
    cur_chapter = chapter
    cur_body: list[str] = []

    def flush() -> None:
        nonlocal cur_title, cur_body
        body_txt = "\n".join(cur_body).strip()
        if cur_title and body_txt:
            sections.append((cur_chapter, cur_title, [body_txt]))
        cur_title = ""
        cur_body = []

    for line in lines:
        m_doc = DOC_TITLE_RE.match(line)
        if m_doc and not line.startswith("##"):
            continue
        m_sub = SUB_HEADING_RE.match(line)
        if m_sub:
            flush()
            heading = m_sub.group(1).strip()
            if line.startswith("## ") and not line.startswith("### "):
                chapter = heading
            cur_chapter = chapter
            cur_title = heading
            continue
        if cur_title:
            cur_body.append(line)
        elif line.strip():
            cur_title = doc_title
            cur_chapter = chapter
            cur_body.append(line)
    flush()

    records: list[ClauseRecord] = []
    for idx, (chap, title, body_list) in enumerate(sections, start=1):
        content = "\n".join(body_list).strip()
        cid = f"{prefix}-{idx:02d}"
        records.append(
            ClauseRecord(
                clause_id=cid,
                title=title,
                doc_title=doc_title,
                chapter=chap,
                source_file=path.name,
                content=content,
                content_hash=compute_clause_hash(title, content),
            )
        )
    return records


def parse_markdown_clauses(path: Path) -> list[ClauseRecord]:
    """Parse structured compliance markdown (or arbitrary BYOD markdown) into clause-level records."""
    lines = path.read_text(encoding="utf-8").splitlines()
    doc_title = path.stem
    chapter = "未分章"
    records: list[ClauseRecord] = []

    current_id: str | None = None
    current_title: str = ""
    current_chapter: str = chapter
    body_lines: list[str] = []

    def flush() -> None:
        nonlocal current_id, current_title, body_lines
        if current_id is not None:
            content = "\n".join(body_lines).strip()
            records.append(
                ClauseRecord(
                    clause_id=current_id,
                    title=current_title,
                    doc_title=doc_title,
                    chapter=current_chapter,
                    source_file=path.name,
                    content=content,
                    content_hash=compute_clause_hash(current_title, content),
                )
            )
        current_id = None
        current_title = ""
        body_lines = []

    for line in lines:
        m_doc = DOC_TITLE_RE.match(line)
        if m_doc and not line.startswith("##"):
            doc_title = m_doc.group(1).strip()
            continue

        m_chap = CHAPTER_HEADING_RE.match(line)
        if m_chap and not line.startswith("###"):
            flush()
            chapter = m_chap.group(1).strip()
            continue

        m_clause = CLAUSE_HEADING_RE.match(line)
        if m_clause:
            flush()
            current_id = m_clause.group(1).strip()
            current_title = m_clause.group(2).strip()
            current_chapter = chapter
            continue

        if current_id is not None:
            body_lines.append(line)

    flush()
    if not records:
        return _parse_generic_markdown(path, lines, doc_title)
    return records


def load_corpus_clauses(corpus_path: Path) -> list[ClauseRecord]:
    """Load Markdown (.md) and PDF (.pdf) documents from either a directory or a single file."""
    path = Path(corpus_path)
    if path.is_file():
        if path.suffix.lower() == ".md":
            return parse_markdown_clauses(path)
        if path.suffix.lower() == ".pdf":
            from veriguard.kb.pdf_parser import parse_pdf_clauses

            return parse_pdf_clauses(path)
        return []

    all_records: list[ClauseRecord] = []
    for md_file in sorted(path.glob("*.md")):
        all_records.extend(parse_markdown_clauses(md_file))
    pdf_files = sorted(path.glob("*.pdf"))
    if pdf_files:
        from veriguard.kb.pdf_parser import parse_pdf_clauses

        for pdf_file in pdf_files:
            all_records.extend(parse_pdf_clauses(pdf_file))
    return all_records
