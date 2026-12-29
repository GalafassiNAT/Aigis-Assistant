"""Ferramentas de percepção 0% GPU: visão CPU, SystemAtlas e grafo do Obsidian."""

from __future__ import annotations

import asyncio
import json


async def analyze_image(path: str, question: str = "", use_fallback: bool = False) -> str:
    """Analisa uma imagem local (OCR CPU + VLM/fallback opcional)."""
    from perception.vision_service import VisionService

    result = await VisionService.get_instance().analyze_image(
        path,
        question=question or None,
        prefer_fallback=bool(use_fallback),
    )
    return result.to_tool_json()


async def inspect_screen(question: str = "", use_fallback: bool = False) -> str:
    """Captura a tela atual momentaneamente no Linux, lê janela + texto e apaga o snapshot."""
    from perception.vision_service import VisionService

    result = await VisionService.get_instance().capture_and_inspect_screen(
        question=question or None,
        prefer_fallback=bool(use_fallback),
    )
    return result.to_tool_json()


async def inspect_machine_state(top_n_procs: int = 8) -> str:
    """Lê telemetria em tempo real de CPU, RAM, VRAM AMD, processos, Docker, portas e janelas."""
    from perception.system_atlas import SystemAtlas

    data = await asyncio.to_thread(SystemAtlas.get_instance().inspect_machine_state, top_n_procs)
    return json.dumps(data, ensure_ascii=False)


async def inspect_directory_tree(path: str = ".", max_depth: int = 3) -> str:
    """Lista rapidamente a árvore de pastas e arquivos de um diretório usando `fd`."""
    from perception.system_atlas import SystemAtlas

    data = await asyncio.to_thread(SystemAtlas.get_instance().inspect_directory_tree, path, max_depth)
    return json.dumps(data, ensure_ascii=False)


async def search_codebase(query: str, root: str = "", file_glob: str = "") -> str:
    """Busca símbolos ou trechos de texto em arquivos/projetos via `ripgrep`."""
    from perception.system_atlas import SystemAtlas

    data = await asyncio.to_thread(
        SystemAtlas.get_instance().search_codebase,
        query,
        root or None,
        file_glob or None,
    )
    return json.dumps(data, ensure_ascii=False)


async def search_obsidian_graph(query: str, limit: int = 5) -> str:
    """Pesquisa notas no Obsidian Vault sob demanda (0% GPU) respeitando `exclude_paths`."""
    from perception.obsidian_graph import ObsidianGraphIndex

    results = await asyncio.to_thread(ObsidianGraphIndex.get_instance().search_notes, query, limit)
    return json.dumps({"results": results}, ensure_ascii=False)


async def read_obsidian_note_with_links(note_name: str, depth: int = 1) -> str:
    """Lê uma nota completa do Obsidian e navega pelos `[[wikilinks]]` e backlinks até `depth`."""
    from perception.obsidian_graph import ObsidianGraphIndex

    data = await asyncio.to_thread(ObsidianGraphIndex.get_instance().get_neighborhood, note_name, depth)
    return json.dumps(data, ensure_ascii=False)


async def write_aigis_brain_note(filename: str, title: str, content: str, links: str = "") -> str:
    """Cria ou atualiza uma nota estruturada no diretório próprio `Aigis Brain` do Obsidian."""
    from perception.obsidian_graph import ObsidianGraphIndex

    link_list = [x.strip() for x in links.split(",") if x.strip()] if links else []
    saved = await asyncio.to_thread(
        ObsidianGraphIndex.get_instance().write_aigis_brain_note,
        filename,
        title,
        content,
        link_list,
    )
    return json.dumps({"success": True, "path": str(saved)}, ensure_ascii=False)


async def read_daily_notes_context(days: int = 3) -> str:
    """Lê sob demanda as últimas `days` Daily Notes do Obsidian e o resumo de mood/energia."""
    from perception.obsidian_graph import ObsidianGraphIndex

    bounded_days = max(1, min(int(days), 14))
    graph = ObsidianGraphIndex.get_instance()
    window = await asyncio.to_thread(graph.get_daily_notes_window, bounded_days)
    snapshot = graph._format_mood_snapshot(window.get("weekly") or [], max_chars=320)
    return json.dumps(
        {
            "daily": window.get("daily") or [],
            "weekly": window.get("weekly") or [],
            "mood_snapshot": snapshot,
        },
        ensure_ascii=False,
    )


ANALYZE_IMAGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "analyze_image",
        "description": "Analisa uma imagem ou print salvo no disco usando OCR local em CPU (0% VRAM) e descrição visual opcional via VLM/fallback.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Caminho do arquivo de imagem no disco."},
                "question": {"type": "string", "description": "Pergunta específica sobre a imagem (opcional)."},
                "use_fallback": {"type": "boolean", "description": "Força análise via VLM/nuvem quando disponível."},
            },
            "required": ["path"],
        },
    },
}

INSPECT_SCREEN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "inspect_screen",
        "description": "Captura momentaneamente a tela atual do desktop Linux, identifica a janela ativa e lê o conteúdo visual/textual com limpeza imediata do snapshot.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "O que observar sobre a tela atual (opcional)."},
                "use_fallback": {"type": "boolean", "description": "Solicita interpretação visual via VLM/nuvem."},
            },
        },
    },
}

INSPECT_MACHINE_STATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "inspect_machine_state",
        "description": "Obtém telemetria instantânea do sistema: CPU, RAM, VRAM AMD, processos, containers Docker, portas TCP e janelas.",
        "parameters": {
            "type": "object",
            "properties": {
                "top_n_procs": {"type": "integer", "description": "Processos principais por RAM (padrão: 8)."},
            },
        },
    },
}

INSPECT_DIRECTORY_TREE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "inspect_directory_tree",
        "description": "Mapeia rapidamente a estrutura de diretórios e arquivos usando `fd` respeitando `.gitignore`.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Diretório raiz (padrão: '.')."},
                "max_depth": {"type": "integer", "description": "Profundidade máxima (padrão: 3)."},
            },
        },
    },
}

SEARCH_CODEBASE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_codebase",
        "description": "Pesquisa rápida via ripgrep (`rg`) por funções, símbolos ou textos no código.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Texto ou expressão de busca."},
                "root": {"type": "string", "description": "Diretório raiz (opcional)."},
                "file_glob": {"type": "string", "description": "Filtro opcional de arquivos (ex: '*.py')."},
            },
            "required": ["query"],
        },
    },
}

SEARCH_OBSIDIAN_GRAPH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_obsidian_graph",
        "description": "Pesquisa notas relevantes no Obsidian Vault sob demanda sem carregar o vault inteiro.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Termos de busca no vault Obsidian."},
                "limit": {"type": "integer", "description": "Máximo de notas (padrão: 5)."},
            },
            "required": ["query"],
        },
    },
}

READ_OBSIDIAN_NOTE_WITH_LINKS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_obsidian_note_with_links",
        "description": "Lê uma nota do Obsidian e traz sua vizinhança no grafo (`[[wikilinks]]` e backlinks).",
        "parameters": {
            "type": "object",
            "properties": {
                "note_name": {"type": "string", "description": "Nome/título da nota ou caminho relativo."},
                "depth": {"type": "integer", "description": "Saltos no grafo (padrão: 1)."},
            },
            "required": ["note_name"],
        },
    },
}

WRITE_AIGIS_BRAIN_NOTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "write_aigis_brain_note",
        "description": "Salva ou organiza sínteses no diretório dedicado `Aigis Brain` do Obsidian Vault com `[[wikilinks]]`.",
        "parameters": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Nome do arquivo Markdown em Aigis Brain."},
                "title": {"type": "string", "description": "Título principal da nota."},
                "content": {"type": "string", "description": "Conteúdo Markdown da síntese."},
                "links": {"type": "string", "description": "Notas separadas por vírgula para [[wikilinks]] (opcional)."},
            },
            "required": ["filename", "title", "content"],
        },
    },
}

READ_DAILY_NOTES_CONTEXT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_daily_notes_context",
        "description": "Lê sob demanda as últimas Daily Notes do Obsidian (humor, energia, foco, tarefas e reflexões).",
        "parameters": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Dias recentes (entre 1 e 14; padrão: 3)."},
            },
        },
    },
}
