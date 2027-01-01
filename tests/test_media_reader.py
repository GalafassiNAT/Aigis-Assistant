"""Testes unitários de `tools/media_reader.py` (PDF e EPUB locais, 0% GPU)."""

import json
import zipfile
from pathlib import Path

from tools.media_reader import read_epub, read_pdf


def test_read_pdf_paginates_pages(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for i in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Conteudo da pagina {i}")
    doc.save(str(pdf_path))
    doc.close()

    res = json.loads(read_pdf(str(pdf_path), start_page=2, end_page=3))
    assert res["success"] is True
    assert res["total_pages"] == 3
    assert res["pages_read"] == "2-3"
    assert "pagina 2" in res["content"]
    assert "pagina 3" in res["content"]
    assert "pagina 1" not in res["content"]


def test_read_epub_lists_and_reads_chapter(tmp_path: Path) -> None:
    epub_path = tmp_path / "book.epub"
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("OEBPS/ch1.xhtml", "<html><body><h1>Capitulo 1</h1><p>Texto inicial.</p></body></html>")
        zf.writestr("OEBPS/ch2.xhtml", "<html><body><h1>Capitulo 2</h1><p>Segundo capitulo.</p></body></html>")

    idx = json.loads(read_epub(str(epub_path), chapter=0))
    assert idx["success"] is True
    assert idx["total_chapters"] == 2

    ch2 = json.loads(read_epub(str(epub_path), chapter=2))
    assert ch2["success"] is True
    assert "Segundo capitulo" in ch2["content"]
