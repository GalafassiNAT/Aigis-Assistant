"""Carregamento e evolução transparente de `data/SOUL.md` (persona estática no Prefix KV Cache).

Mantém `config/SOUL.example.md` genérico no repositório e `data/SOUL.md` gitignored.
Qualquer edição autônoma gera backup `.bak`, registro em changelog JSONL e invalida
o cache do System Prompt para que a alteração passe a valer no próximo turno.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SOUL_LOCAL_PATH = Path("data/SOUL.md")
SOUL_EXAMPLE_PATH = Path("config/SOUL.example.md")
SOUL_CHANGELOG_PATH = Path("data/soul_changelog.jsonl")
MAX_SOUL_CHARS = 1600


def load_soul_text(
    local_path: Path = SOUL_LOCAL_PATH,
    example_path: Path = SOUL_EXAMPLE_PATH,
) -> str:
    """Lê `data/SOUL.md` (ou o template genérico `config/SOUL.example.md`)."""
    for candidate in (local_path, example_path):
        if candidate.exists():
            text = candidate.read_text(encoding="utf-8").strip()
            if text:
                return text[:MAX_SOUL_CHARS]
    return ""


def update_soul(
    new_content: str,
    reason: str = "",
    *,
    local_path: Path = SOUL_LOCAL_PATH,
    changelog_path: Path = SOUL_CHANGELOG_PATH,
) -> str:
    """Atualiza `data/SOUL.md` com backup `.bak`, limite de tamanho e aviso obrigatório."""
    cleaned = (new_content or "").strip()
    if not cleaned:
        return json.dumps({"success": False, "error": "Conteúdo vazio para SOUL.md."}, ensure_ascii=False)
    if len(cleaned) > MAX_SOUL_CHARS:
        return json.dumps(
            {
                "success": False,
                "error": f"SOUL.md excedeu o limite de {MAX_SOUL_CHARS} chars ({len(cleaned)}).",
            },
            ensure_ascii=False,
        )

    local_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path = local_path.with_suffix(".md.bak")
    if local_path.exists():
        shutil.copy2(local_path, backup_path)

    local_path.write_text(cleaned + "\n", encoding="utf-8")

    changelog_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "reason": (reason or "").strip(),
        "chars": len(cleaned),
        "backup": str(backup_path) if backup_path.exists() else None,
    }
    with changelog_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    from core.prompt_builder import invalidate_system_prompt_cache

    invalidate_system_prompt_cache()

    return json.dumps(
        {
            "success": True,
            "path": str(local_path),
            "backup": record["backup"],
            "chars": len(cleaned),
            "notice": "SOUL.md atualizado. AVISE IMEDIATAMENTE ao usuário o que você mudou e por quê.",
        },
        ensure_ascii=False,
    )


UPDATE_SOUL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "update_soul",
        "description": (
            "Atualiza de forma transparente o arquivo local `data/SOUL.md` (valores e voz da Aigis, "
            "máx. 1600 chars) criando backup `.bak` e registrando no changelog. "
            "Sempre informe explicitamente ao usuário após alterar."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "new_content": {"type": "string", "description": "Novo conteúdo completo em Markdown."},
                "reason": {"type": "string", "description": "Resumo curto do porquê da mudança."},
            },
            "required": ["new_content", "reason"],
        },
    },
}
