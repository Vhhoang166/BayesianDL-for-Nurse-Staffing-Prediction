"""
Style the Week 8 DOCX report after Pandoc export.

The visual system follows the Documents skill standard_business_brief preset:
letter portrait, 1-inch margins, Calibri body text, blue heading hierarchy,
fixed-width tables, repeated table headers, and figures scaled to the content
column.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[2]
DOCX_PATH = ROOT / "reports and documents" / "week8_single_facility_prediction_report.docx"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, margin_twips: int = 120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side in ("top", "start", "bottom", "end"):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(margin_twips))
        node.set(qn("w:type"), "dxa")


def set_table_width(table, width_twips: int = 9360) -> None:
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(width_twips))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "4")
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), "D9E2EC")


def keep_row_together(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = tr_pr.find(qn("w:tblHeader"))
    if header is None:
        header = OxmlElement("w:tblHeader")
        tr_pr.append(header)
    header.set(qn("w:val"), "true")


def style_docx(path: Path) -> None:
    doc = Document(str(path))

    heading_blue = RGBColor(46, 116, 181)
    heading_dark = RGBColor(31, 77, 120)
    body_color = RGBColor(31, 41, 55)
    muted = RGBColor(75, 85, 99)

    for section in doc.sections:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)
        section.top_margin = Inches(1)
        section.right_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.header_distance = Inches(0.492)
        section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = body_color
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    heading_specs = [
        ("Title", 20, heading_dark, 0, 12),
        ("Heading 1", 16, heading_blue, 16, 8),
        ("Heading 2", 13, heading_blue, 12, 6),
        ("Heading 3", 12, heading_dark, 8, 4),
    ]
    for style_name, size, color, before, after in heading_specs:
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    caption_style = doc.styles["Caption"] if "Caption" in doc.styles else doc.styles["Normal"]
    if caption_style.name == "Caption":
        caption_style.font.name = "Calibri"
        caption_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        caption_style.font.size = Pt(9)
        caption_style.font.italic = True
        caption_style.font.color.rgb = muted

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text.startswith("Figure "):
            paragraph.style = caption_style
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(10)
        for run in paragraph.runs:
            run.font.name = "Calibri"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            if paragraph.style.name == "Caption":
                run.font.size = Pt(9)
                run.font.italic = True
                run.font.color.rgb = muted
            elif paragraph.style.name.startswith("Heading") or paragraph.style.name == "Title":
                run.font.color.rgb = heading_blue if paragraph.style.name != "Title" else heading_dark
            else:
                run.font.size = Pt(11)
                run.font.color.rgb = body_color

    for table in doc.tables:
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        set_table_width(table)
        set_table_borders(table)
        if table.rows:
            repeat_header(table.rows[0])
        for row_idx, row in enumerate(table.rows):
            keep_row_together(row)
            for cell in row.cells:
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
                set_cell_margins(cell)
                if row_idx == 0:
                    set_cell_shading(cell, "F2F4F7")
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(2)
                    for run in paragraph.runs:
                        run.font.name = "Calibri"
                        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
                        run.font.size = Pt(8.5)
                        run.font.color.rgb = body_color
                        if row_idx == 0:
                            run.font.bold = True
                            run.font.color.rgb = heading_dark

    max_width = Inches(6.3)
    for shape in doc.inline_shapes:
        if shape.width > max_width:
            ratio = max_width / shape.width
            shape.width = max_width
            shape.height = int(shape.height * ratio)

    doc.save(str(path))


if __name__ == "__main__":
    style_docx(DOCX_PATH)
