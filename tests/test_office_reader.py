"""Testes unitários de `tools/office_reader.py` (.docx, .xlsx, .pptx — 0% GPU)."""

import json
from pathlib import Path

from tools.office_reader import read_docx, read_pptx, read_xlsx


def test_read_docx_paragraphs_and_table(tmp_path: Path) -> None:
    import docx

    p = tmp_path / "doc.docx"
    d = docx.Document()
    d.add_paragraph("Relatório de arquitetura.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Campo"
    tbl.cell(0, 1).text = "Valor"
    tbl.cell(1, 0).text = "VRAM"
    tbl.cell(1, 1).text = "8GB"
    d.save(str(p))

    res = json.loads(read_docx(str(p)))
    assert res["success"] is True
    assert "Relatório de arquitetura." in res["content"]
    assert "VRAM | 8GB" in res["content"]


def test_read_xlsx_sheets_and_rows(tmp_path: Path) -> None:
    import openpyxl

    p = tmp_path / "plan.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Resumo"
    ws.append(["Modelo", "tok/s"])
    ws.append(["qwen35-iq4", 47.0])
    wb.save(str(p))

    res = json.loads(read_xlsx(str(p)))
    assert res["success"] is True
    assert res["sheets"] == ["Resumo"]
    assert "qwen35-iq4 | 47" in res["content"]


def test_read_pptx_slides(tmp_path: Path) -> None:
    from pptx import Presentation

    p = tmp_path / "deck.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Banca TCC"
    slide.placeholders[1].text = "Resultados empíricos na RX 7600"
    prs.save(str(p))

    res = json.loads(read_pptx(str(p)))
    assert res["success"] is True
    assert res["total_slides"] == 1
    assert "Banca TCC" in res["content"]
    assert "RX 7600" in res["content"]
