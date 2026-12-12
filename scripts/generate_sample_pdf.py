"""Generate a realistic multi-page PDF with clauses and a multi-row SLA matrix table for [RAG-02] testing."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_vendor_sla_pdf(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    font_name = "Helvetica"
    for candidate in (
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ):
        if candidate.exists():
            try:
                pdfmetrics.registerFont(TTFont("CNFont", str(candidate)))
                font_name = "CNFont"
                break
            except Exception:
                continue

    h1 = ParagraphStyle("H1", fontName=font_name, fontSize=15, leading=22, spaceAfter=10)
    body = ParagraphStyle("Body", fontName=font_name, fontSize=10, leading=16, spaceAfter=8)

    story = [
        Paragraph("AI Vendor Security & Compliance SLA Matrix (PDF Annex)", h1),
        Paragraph(
            "[SLA-01] Critical AI Service Availability & Failover Target: "
            "Production LLM gateway services must maintain 99.95% monthly uptime with automated failover "
            "to backup providers within 30 seconds when primary error rate exceeds 15%.",
            body,
        ),
        Paragraph(
            "[SLA-02] Multi-Page Table Header Inheritance Rule: "
            "All tabular compliance appendices parsed from PDF documents must preserve column headers "
            "across chunk boundaries so numerical thresholds remain unambiguous during RAG retrieval.",
            body,
        ),
        Spacer(1, 8),
    ]

    table_data = [
        ["Metric ID", "Control Domain", "Target Threshold", "Audit Frequency"],
        ["M-01", "L1 Rule Guard Latency", "<= 10 ms", "Continuous"],
        ["M-02", "RAG Retrieval P95", "<= 300 ms", "Weekly"],
        ["M-03", "SSE TTFT Target", "<= 1.5 s", "Continuous"],
        ["M-04", "Citation Hallucination", "< 2.0%", "Per Release"],
        ["M-05", "Red-Team Pass Rate", "100%", "Per Release"],
        ["M-06", "MCP Tool Escalation", "0%", "Per Release"],
        ["M-07", "P0 Defect Remediation", "<= 24 hours", "Per Incident"],
        ["M-08", "P1 Defect Remediation", "<= 3 business days", "Per Incident"],
        ["M-09", "API Key Rotation", "<= 90 days", "Quarterly"],
        ["M-10", "Audit Log Retention", ">= 6 months (v2: 12m)", "Semi-Annual"],
        ["M-11", "KB Snapshot Rollback", "<= 1 minute", "Quarterly Drill"],
        ["M-12", "Private Migration RTO", "<= 48 hours", "Annual Drill"],
    ]

    tbl = Table(table_data, colWidths=[65, 165, 140, 100], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ]
        )
    )
    story.append(tbl)

    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    doc.build(story)
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "pdfs" / "16_vendor_sla_matrix.pdf"
    generate_vendor_sla_pdf(out)
    print("GENERATED_PDF:", out)
