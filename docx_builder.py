#!/usr/bin/env python3
"""Build a Word file with true right-to-left layout from OCR rows, marking uncertain words."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

BODY_FONT = "Arial"
HEADING_FONT = "Arial"


def _rtl_paragraph(paragraph, align_right: bool = True) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    pPr.append(bidi)
    if align_right:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT


def _rtl_run(run, font: str = BODY_FONT) -> None:
    rPr = run._element.get_or_add_rPr()
    rtl = OxmlElement("w:rtl")
    rPr.append(rtl)
    fonts = rPr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rPr.insert(0, fonts)
    fonts.set(qn("w:cs"), font)
    szCs = OxmlElement("w:szCs")
    szCs.set(qn("w:val"), "24")
    rPr.append(szCs)


def _section_rtl(document) -> None:
    for section in document.sections:
        sectPr = section._sectPr
        bidi = OxmlElement("w:bidi")
        sectPr.append(bidi)


def build_docx(path: Path, title: str, pages: list[tuple[str, list[dict]]], params: dict) -> None:
    document = Document()
    _section_rtl(document)

    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:cs"), BODY_FONT)

    heading = document.add_paragraph()
    _rtl_paragraph(heading)
    run = heading.add_run(title)
    run.bold = True
    run.font.size = Pt(20)
    _rtl_run(run, HEADING_FONT)

    note = document.add_paragraph()
    _rtl_paragraph(note)
    run = note.add_run(
        "طبقة تحقّق: الكلمات المظلَّلة بالأصفر قرأها المحرّك بثقة منخفضة، فتحتاج مراجعة بشرية. "
        "ولا يعني غياب التظليل أن القراءة صحيحة قطعًا، بل أنها قراءة عالية الثقة."
    )
    run.font.size = Pt(10)
    _rtl_run(run)

    flagged_total = 0
    for page_name, rows in pages:
        document.add_page_break()
        head = document.add_paragraph()
        _rtl_paragraph(head)
        run = head.add_run(f"— صفحة {page_name} —")
        run.bold = True
        run.font.size = Pt(14)
        _rtl_run(run, HEADING_FONT)

        for row in rows:
            if not row["text"].strip():
                continue
            p = document.add_paragraph()
            _rtl_paragraph(p)
            p.paragraph_format.space_after = Pt(2)
            words = row["words"] or [{"w": row["text"], "c": row["conf"]}]
            for k, item in enumerate(words):
                word, conf = item["w"], item["c"]
                run = p.add_run(word + (" " if k < len(words) - 1 else ""))
                _rtl_run(run)
                if word in row["flagged"]:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                    flagged_total += 1

    if flagged_total:
        document.add_page_break()
        head = document.add_paragraph()
        _rtl_paragraph(head)
        run = head.add_run("قائمة المواضع المشكوك فيها")
        run.bold = True
        run.font.size = Pt(14)
        _rtl_run(run, HEADING_FONT)
        for page_name, rows in pages:
            for row in rows:
                if not row["flagged"] and not row["line_flagged"]:
                    continue
                p = document.add_paragraph()
                _rtl_paragraph(p)
                run = p.add_run(
                    f'صفحة {page_name} · سطر {row["i"] + 1} · ثقة {row["conf"]:.2f} · '
                    + ("كلمات: " + "، ".join(row["flagged"]) if row["flagged"] else "السطر كله")
                )
                run.font.size = Pt(9)
                _rtl_run(run)

    document.save(str(path))
