"""Testes do Bloco A: roteamento de ferramentas, orçamento de contexto local e cache FastEmbed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import client as core_client  # noqa: E402
from memory import embeddings as mem_embeddings  # noqa: E402
from tools.system import ALL_TOOL_SCHEMAS  # noqa: E402


def test_should_enable_tools_on_path_and_install_requests() -> None:
    msg_path = "não tenho o RapidVideOCR, queria usar ele no path /home/user/videos/aula.mkv"
    assert core_client.should_enable_tools(msg_path) is True
    assert core_client.should_enable_tools("consegue instalar o pacote ripgrep?") is True
    # Perguntas conceituais explícitas continuam sem ferramentas
    assert core_client.should_enable_tools("o que você acha de usar Python para automação?") is False


def test_local_budget_preserves_recent_history_with_full_tool_schemas() -> None:
    core_client.invalidate_system_prompt_cache()
    sys_prompt = core_client.load_system_prompt(force_reload=True)
    # Prompt enxuto não duplica assinaturas de ferramentas em prosa
    assert 'execute_command(command="' not in sys_prompt
    assert len(sys_prompt) < 6000

    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Quero rodar OCR em um vídeo no caminho /home/user/video.mkv"},
        {"role": "assistant", "content": "Certo, vou verificar se o utilitário está instalado."},
        {"role": "user", "content": "rode os comandos de shell mesmo"},
    ]
    budget = core_client._compute_local_message_budget(msgs, ALL_TOOL_SCHEMAS)
    removed = core_client._trim_messages_for_budget(msgs, budget)
    assert removed == 0
    assert len(msgs) == 4


def test_pop_oldest_history_entry_cleans_orphan_tool_messages() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "list_files"}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a, b, c"},
        {"role": "user", "content": "agora explique"},
    ]
    assert core_client._pop_oldest_history_entry(msgs) is True
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_fastembed_cache_dir_respects_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_cache = tmp_path / "custom_fastembed"
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(custom_cache))
    resolved = mem_embeddings._resolve_cache_dir()
    assert resolved == str(custom_cache)
    assert custom_cache.exists()
