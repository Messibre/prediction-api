"""CSV and PDF files. Text cells that a spreadsheet would run as a formula are made harmless."""

import csv
import io
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

FONT = "GezanaSans"  # Latin and Amharic letters
pdfmetrics.registerFont(TTFont(FONT, str(Path(__file__).parent / "fonts" / "NotoSansEthiopic.ttf")))


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    return str(value)


def safe_cell(value: Any) -> str:
    out = text(value)
    if isinstance(value, (int, float)):
        return out
    return "'" + out if re.match(r"[\s\u200b-\u200f\u2060\ufeff]*[=+\-@\uff1d\uff0b\uff0d\uff20]|[\t\r\n]", out) else out


def to_csv(columns: list[tuple[str, str]], rows: list[dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([label for _, label in columns])
    writer.writerows([safe_cell(r.get(key)) for key, _ in columns] for r in rows)
    return ("\ufeff" + buffer.getvalue()).encode()  # the mark lets Excel read Amharic


def to_pdf(title: str, subtitle: str, columns: list[tuple[str, str]], rows: list[dict[str, Any]]) -> bytes:
    body = ParagraphStyle("b", fontName=FONT, fontSize=8, leading=11)
    head = ParagraphStyle("h", parent=body, fontSize=16, leading=22)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36, title=title)
    cells = [[Paragraph(escape(label), body) for _, label in columns]] + [[Paragraph(escape(text(r.get(k))), body) for k, _ in columns] for r in rows]
    table = Table(cells, colWidths=[doc.width / len(columns)] * len(columns), repeatRows=1, splitInRow=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef2")), ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9cfd4")), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    parts = [Paragraph(escape(title), head), Paragraph(escape(subtitle), body), Spacer(1, 10), table]
    if not rows:
        parts.append(Paragraph("There is no data for these days.", body))
    doc.build(parts)
    return buffer.getvalue()
