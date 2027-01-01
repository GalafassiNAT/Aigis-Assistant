"""Leitores paginados de mídia local (PDF, EPUB e mangás CBZ/pasta) — 0% GPU VRAM.

Todas as funções retornam recortes controlados (`max_chars` / faixa de páginas)
para não estourar o contexto local (`16K` no Qwen3.5-9B).
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})


def read_pdf(
    path: str,
    start_page: int = 1,
    end_page: int = 3,
    max_chars: int = 5000,
) -> str:
    """Lê faixa de páginas (1-based) de um PDF via PyMuPDF e informa `total_pages` + TOC."""
    try:
        import pymupdf

        pdf_path = Path(path).expanduser().resolve()
        if not pdf_path.exists() or not pdf_path.is_file():
            return json.dumps({"success": False, "error": f"PDF não encontrado: '{pdf_path}'."}, ensure_ascii=False)

        with pymupdf.open(str(pdf_path)) as doc:
            total = len(doc)
            if total == 0:
                return json.dumps({"success": True, "path": str(pdf_path), "total_pages": 0, "content": ""}, ensure_ascii=False)
            sp = max(1, min(int(start_page), total))
            ep = max(sp, min(int(end_page), total))
            chunks: list[str] = []
            for pno in range(sp - 1, ep):
                txt = (doc[pno].get_text("text") or "").strip()
                if txt:
                    chunks.append(f"--- Página {pno + 1}/{total} ---\n{txt}")
            joined = "\n\n".join(chunks)
            toc = [f"{'  ' * max(0, lvl - 1)}{title} (p.{pg})" for lvl, title, pg in (doc.get_toc() or [])[:25]]

        return json.dumps(
            {
                "success": True,
                "path": str(pdf_path),
                "total_pages": total,
                "pages_read": f"{sp}-{ep}",
                "toc": toc,
                "content": joined[:max_chars],
                "truncated": len(joined) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def read_epub(path: str, chapter: int = 0, max_chars: int = 5000) -> str:
    """Lista capítulos (`chapter=0`) ou lê o capítulo `N` (1-based) de um EPUB (zipfile + bs4)."""
    try:
        epub_path = Path(path).expanduser().resolve()
        if not epub_path.exists() or not epub_path.is_file():
            return json.dumps({"success": False, "error": f"EPUB não encontrado: '{epub_path}'."}, ensure_ascii=False)

        with zipfile.ZipFile(epub_path, "r") as zf:
            docs = sorted(
                n for n in zf.namelist()
                if n.lower().endswith((".xhtml", ".html", ".htm"))
                and not Path(n).name.lower().startswith("toc")
            )
            if not docs:
                return json.dumps({"success": True, "total_chapters": 0, "chapters": [], "content": ""}, ensure_ascii=False)
            if int(chapter) <= 0:
                return json.dumps(
                    {
                        "success": True,
                        "path": str(epub_path),
                        "total_chapters": len(docs),
                        "chapters": [{"index": i + 1, "entry": n} for i, n in enumerate(docs[:40])],
                    },
                    ensure_ascii=False,
                )
            idx = max(1, min(int(chapter), len(docs))) - 1
            raw = zf.read(docs[idx]).decode("utf-8", errors="replace")
            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = " ".join(soup.get_text("\n").split())
            return json.dumps(
                {
                    "success": True,
                    "path": str(epub_path),
                    "chapter": idx + 1,
                    "total_chapters": len(docs),
                    "entry": docs[idx],
                    "content": text[:max_chars],
                    "truncated": len(text) > max_chars,
                },
                ensure_ascii=False,
            )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def read_manga_pages(
    path: str,
    start_page: int = 1,
    end_page: int = 3,
    max_chars: int = 4000,
) -> str:
    """Extrai texto de páginas de mangá (`.cbz`/`.zip` ou pasta) via RapidOCR em CPU (0% GPU)."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        target = Path(path).expanduser().resolve()
        if not target.exists():
            return json.dumps({"success": False, "error": f"Caminho não encontrado: '{target}'."}, ensure_ascii=False)

        ocr = RapidOCR()
        pages_out: list[str] = []

        if target.is_dir():
            imgs = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
            total = len(imgs)
            if total == 0:
                return json.dumps({"success": True, "total_pages": 0, "content": ""}, ensure_ascii=False)
            sp = max(1, min(int(start_page), total))
            ep = max(sp, min(int(end_page), total))
            for i in range(sp - 1, ep):
                res, _ = ocr(str(imgs[i]))
                lines = [item[1] for item in (res or []) if len(item) >= 2 and item[1]]
                pages_out.append(f"--- Página {i + 1}/{total} ({imgs[i].name}) ---\n" + " ".join(lines))
        else:
            with zipfile.ZipFile(target, "r") as zf:
                imgs = sorted(n for n in zf.namelist() if Path(n).suffix.lower() in _IMAGE_EXTS)
                total = len(imgs)
                if total == 0:
                    return json.dumps({"success": True, "total_pages": 0, "content": ""}, ensure_ascii=False)
                sp = max(1, min(int(start_page), total))
                ep = max(sp, min(int(end_page), total))
                for i in range(sp - 1, ep):
                    raw_bytes = zf.read(imgs[i])
                    res, _ = ocr(raw_bytes)
                    lines = [item[1] for item in (res or []) if len(item) >= 2 and item[1]]
                    pages_out.append(f"--- Página {i + 1}/{total} ({Path(imgs[i]).name}) ---\n" + " ".join(lines))

        joined = "\n\n".join(pages_out)
        return json.dumps(
            {
                "success": True,
                "path": str(target),
                "total_pages": total,
                "pages_read": f"{sp}-{ep}",
                "note": "OCR extrai apenas texto/balões (0% GPU); para descrição visual de quadros, use analyze_image.",
                "content": joined[:max_chars],
                "truncated": len(joined) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


READ_PDF_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_pdf",
        "description": "Lê faixa de páginas (1-based) de um arquivo PDF local (0% GPU) com sumário/TOC.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do PDF."},
                "start_page": {"type": "integer", "description": "Página inicial (padrão 1)."},
                "end_page": {"type": "integer", "description": "Página final (padrão 3)."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 5000)."},
            },
            "required": ["path"],
        },
    },
}

READ_EPUB_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_epub",
        "description": "Lista capítulos (chapter=0) ou lê um capítulo específico (1-based) de um EPUB local.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do EPUB."},
                "chapter": {"type": "integer", "description": "0 para listar índice; N>=1 para ler capítulo."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 5000)."},
            },
            "required": ["path"],
        },
    },
}

READ_MANGA_PAGES_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_manga_pages",
        "description": "Extrai texto de balões em páginas de mangá (.cbz/.zip ou pasta de imagens) via RapidOCR em CPU (0% GPU).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do .cbz/.zip ou pasta de imagens."},
                "start_page": {"type": "integer", "description": "Página inicial (padrão 1)."},
                "end_page": {"type": "integer", "description": "Página final (padrão 3)."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 4000)."},
            },
            "required": ["path"],
        },
    },
}
