"""Leitores modulares de documentos Office (`.docx`, `.xlsx`, `.pptx`) — 0% GPU VRAM.

Devolvem texto estruturado, tabelas resumidas e paginação controlada (`max_chars`)
para caber no contexto local sem desperdiçar tokens.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_docx(path: str, max_chars: int = 6000) -> str:
    """Lê parágrafos e tabelas de um arquivo Word (`.docx`)."""
    try:
        import docx

        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            return json.dumps({"success": False, "error": f"DOCX não encontrado: '{p}'."}, ensure_ascii=False)

        doc = docx.Document(str(p))
        lines = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        for t_idx, table in enumerate(doc.tables, start=1):
            lines.append(f"\n[Tabela {t_idx}]")
            for row in table.rows[:30]:
                lines.append(" | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells))
        joined = "\n".join(lines)
        return json.dumps(
            {
                "success": True,
                "path": str(p),
                "paragraphs": len(doc.paragraphs),
                "tables": len(doc.tables),
                "content": joined[:max_chars],
                "truncated": len(joined) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def read_xlsx(
    path: str,
    sheet: str = "",
    max_rows: int = 50,
    max_chars: int = 6000,
) -> str:
    """Lista abas ou lê linhas tabulares de uma planilha Excel (`.xlsx`)."""
    try:
        import openpyxl

        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            return json.dumps({"success": False, "error": f"XLSX não encontrado: '{p}'."}, ensure_ascii=False)

        wb = openpyxl.load_workbook(str(p), read_only=True, data_only=True)
        try:
            sheet_names = list(wb.sheetnames)
            target_name = sheet.strip() if sheet and sheet.strip() in sheet_names else sheet_names[0]
            ws = wb[target_name]
            rows_out: list[str] = []
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                if r_idx > max(1, int(max_rows)):
                    break
                vals = ["" if v is None else str(v).replace("\n", " ") for v in row]
                if any(vals):
                    rows_out.append(" | ".join(vals))
            joined = "\n".join(rows_out)
        finally:
            wb.close()

        return json.dumps(
            {
                "success": True,
                "path": str(p),
                "sheets": sheet_names,
                "active_sheet": target_name,
                "rows_read": len(rows_out),
                "content": joined[:max_chars],
                "truncated": len(joined) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def read_pptx(
    path: str,
    start_slide: int = 1,
    end_slide: int = 15,
    max_chars: int = 6000,
) -> str:
    """Lê texto e notas de apresentações PowerPoint (`.pptx`) por faixa de slides."""
    try:
        from pptx import Presentation

        p = Path(path).expanduser().resolve()
        if not p.exists() or not p.is_file():
            return json.dumps({"success": False, "error": f"PPTX não encontrado: '{p}'."}, ensure_ascii=False)

        prs = Presentation(str(p))
        total = len(prs.slides)
        if total == 0:
            return json.dumps({"success": True, "path": str(p), "total_slides": 0, "content": ""}, ensure_ascii=False)

        sp = max(1, min(int(start_slide), total))
        ep = max(sp, min(int(end_slide), total))
        chunks: list[str] = []
        for idx in range(sp - 1, ep):
            slide = prs.slides[idx]
            texts = [
                shape.text.strip()
                for shape in slide.shapes
                if getattr(shape, "has_text_frame", False) and shape.text.strip()
            ]
            if texts:
                chunks.append(f"--- Slide {idx + 1}/{total} ---\n" + "\n".join(texts))
        joined = "\n\n".join(chunks)
        return json.dumps(
            {
                "success": True,
                "path": str(p),
                "total_slides": total,
                "slides_read": f"{sp}-{ep}",
                "content": joined[:max_chars],
                "truncated": len(joined) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


READ_DOCX_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_docx",
        "description": "Lê parágrafos e tabelas de um documento Word (.docx) local (0% GPU).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do arquivo .docx."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 6000)."},
            },
            "required": ["path"],
        },
    },
}

READ_XLSX_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_xlsx",
        "description": "Lista abas e lê linhas tabulares de uma planilha Excel (.xlsx) local (0% GPU).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do arquivo .xlsx."},
                "sheet": {"type": "string", "description": "Nome da aba (opcional; padrão primeira)."},
                "max_rows": {"type": "integer", "description": "Máximo de linhas (padrão 50)."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 6000)."},
            },
            "required": ["path"],
        },
    },
}

READ_PPTX_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_pptx",
        "description": "Lê texto de apresentações PowerPoint (.pptx) por faixa de slides (0% GPU).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do arquivo .pptx."},
                "start_slide": {"type": "integer", "description": "Slide inicial (padrão 1)."},
                "end_slide": {"type": "integer", "description": "Slide final (padrão 15)."},
                "max_chars": {"type": "integer", "description": "Limite de caracteres (padrão 6000)."},
            },
            "required": ["path"],
        },
    },
}
