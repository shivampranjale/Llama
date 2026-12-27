"""PDF export for research reports."""

from __future__ import annotations

from html import escape
from io import BytesIO


def render_report_pdf(title: str, report: str) -> bytes:
    """Render a plain-text report into a downloadable PDF document."""
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        alignment=TA_LEFT,
        leading=14,
        spaceAfter=7,
    )
    story = [Paragraph(escape(title), styles["Title"]), Spacer(1, 0.2 * inch)]
    for line in report.splitlines():
        if line.startswith("# "):
            story.append(Paragraph(escape(line[2:]), styles["Heading1"]))
        elif line.startswith("## "):
            story.append(Paragraph(escape(line[3:]), styles["Heading2"]))
        elif line.startswith("- "):
            story.append(Paragraph("&bull; " + escape(line[2:]), body_style))
        elif line.strip():
            story.append(Paragraph(escape(line), body_style))
        else:
            story.append(Spacer(1, 0.08 * inch))
    document.build(story, onFirstPage=_add_footer, onLaterPages=_add_footer)
    return buffer.getvalue()


def _add_footer(canvas: object, document: object) -> None:
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8DEE9"))
    canvas.line(0.7 * inch, 0.5 * inch, 7.8 * inch, 0.5 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(0.7 * inch, 0.33 * inch, "Research and educational use only")
    canvas.drawRightString(7.8 * inch, 0.33 * inch, f"Page {document.page}")
    canvas.restoreState()
