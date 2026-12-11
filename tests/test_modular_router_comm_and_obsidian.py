"""Testes unitários para registro modular de modelos, KV cache dinâmico,
`CommunicationRouter` e `ObsidianGraphIndex` (Daily Notes + Aigis Brain).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.communication_router import (
    CommunicationRouter,
    ProactiveIntent,
    resolve_modality,
)
from core.model_router import ModelRouter, load_preset_registry
from perception.obsidian_graph import ObsidianGraphIndex


def test_preset_registry_reads_roles_and_kv_cache_and_prunes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset_file = tmp_path / "models_preset.ini"
    preset_file.write_text(
        "version = 1\n\n"
        "[*]\n"
        "c = 8192\n\n"
        "; @role: fast\n"
        "; @kv_cache: true\n"
        "[custom-fast]\n"
        "model = /tmp/fast.gguf\n\n"
        "; @role: deep\n"
        "; @kv_cache: true\n"
        "[custom-deep]\n"
        "model = /tmp/deep.gguf\n\n"
        "[custom-think]\n"
        "; @role: think\n"
        "; @kv_cache: false\n"
        "model = /tmp/think.gguf\n",
        encoding="utf-8",
    )

    roles, meta = load_preset_registry(preset_file)
    assert roles["fast"] == "custom-fast"
    assert roles["deep"] == "custom-deep"
    assert roles["think"] == "custom-think"
    assert meta["custom-deep"]["kv_cache"] is True
    assert meta["custom-think"]["kv_cache"] is False

    kv_dir = tmp_path / "kv_cache"
    kv_dir.mkdir()
    monkeypatch.setenv("LLAMA_MODELS_PRESET", str(preset_file))
    monkeypatch.setenv("AIGIS_KV_CACHE_DIR", str(kv_dir))
    monkeypatch.delenv("LLAMA_MODEL_ALIAS", raising=False)
    monkeypatch.delenv("LLAMA_FAST_PRESET", raising=False)
    monkeypatch.delenv("LLAMA_DEEP_PRESET", raising=False)
    monkeypatch.delenv("LLAMA_THINK_PRESET", raising=False)

    router = ModelRouter()
    assert router.local_fast_preset == "custom-fast"
    assert router.local_deep_preset == "custom-deep"
    assert router.local_think_preset == "custom-think"

    h1 = router.compute_prompt_hash("system prompt v1")
    h2 = router.compute_prompt_hash("system prompt v2")
    assert h1 != h2
    f_old = kv_dir / router.kv_slot_filename("custom-deep", h1)
    f_new = kv_dir / router.kv_slot_filename("custom-deep", h2)
    f_old.write_bytes(b"old")
    f_new.write_bytes(b"new")
    router._prune_kv_cache_files("custom-deep", keep_filename=f_new.name, max_files=2)
    assert not f_old.exists()
    assert f_new.exists()


def test_communication_router_modality_presence_and_voice_queue() -> None:
    short_intent = ProactiveIntent(
        intent_type="idle_curiosity_question",
        text="Vi suas notas de Sistemas Distribuídos, quer conectar ao TCC?",
    )
    assert resolve_modality(short_intent) == "spoken_ok"

    link_intent = ProactiveIntent(
        intent_type="idle_curiosity_question",
        text="Achei este artigo: https://arxiv.org/abs/2405.14831",
        urls=["https://arxiv.org/abs/2405.14831"],
    )
    assert resolve_modality(link_intent) == "rich_media"

    state_store: dict[str, dict] = {}

    async def fake_set_state(key: str, val: dict, expire_seconds: int = 0) -> None:
        state_store[key] = val

    async def fake_get_state(key: str):
        return state_store.get(key)

    fake_bus = SimpleNamespace(
        set_state=AsyncMock(side_effect=fake_set_state),
        get_state=AsyncMock(side_effect=fake_get_state),
        publish_proactive_alert=AsyncMock(return_value="1-0"),
    )

    comm = CommunicationRouter(bus=fake_bus)  # type: ignore[arg-type]

    async def _run() -> None:
        await comm.set_active_channel("voice")
        d1 = await comm.dispatch(short_intent)
        assert d1["target_adapter"] == "voice"
        assert d1["modality"] == "spoken_ok"

        popped = await comm.pop_voice_pause_queue()
        assert popped is not None
        assert popped["text"] == short_intent.text
        assert await comm.pop_voice_pause_queue() is None

        # Mesmo com voz ativa, URL força entrega visual no Discord
        d2 = await comm.dispatch(link_intent)
        assert d2["target_adapter"] == "discord"
        assert d2["modality"] == "rich_media"

    asyncio.run(_run())


def test_obsidian_graph_index_daily_links_exclusions_and_aigis_brain(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    daily = vault / "Daily Notes"
    secrets_dir = vault / "secrets"
    daily.mkdir(parents=True)
    secrets_dir.mkdir(parents=True)

    cfg_path = tmp_path / "obsidian_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "vault_path": str(vault),
                "daily_notes_rel_path": "Daily Notes",
                "daily_notes_regex": r"^(\d{4}-\d{2}-\d{2})\s*\([^)]+\)$",
                "aigis_brain_rel_path": "Aigis Brain",
                "exclude_paths": [".obsidian", "secrets", ".env"],
            }
        ),
        encoding="utf-8",
    )

    (secrets_dir / "tokens.md").write_text("SECRET_TOKEN=123456", encoding="utf-8")
    (daily / "2026-12-01 (ter).md").write_text(
        "---\nhumor: cansada mas focada\nenergia: 6/10\n---\n\n## 🎯 Foco de Hoje\nEstudar [[HippoRAG]] e [[TCC UTFPR]].\n",
        encoding="utf-8",
    )
    (daily / "2026-12-02 (qua).md").write_text(
        "---\nhumor: motivada\nenergia: 8/10\n---\n\n## 🎯 Foco de Hoje\nModularizar grafo do [[Aigis]].\n",
        encoding="utf-8",
    )
    (vault / "TCC UTFPR.md").write_text(
        "# TCC\nIntegração de [[HippoRAG]] com [[Aigis]]. #tcc #pesquisa\n",
        encoding="utf-8",
    )
    (vault / "HippoRAG.md").write_text(
        "# HippoRAG\nRecuperação multi-salto com grafos.\n",
        encoding="utf-8",
    )
    (vault / "Aigis.md").write_text(
        "# Aigis\nAssistente local autônoma.\n",
        encoding="utf-8",
    )

    graph = ObsidianGraphIndex(config_path=cfg_path)
    stats = graph.build_index()
    assert stats["daily_notes"] == 2
    assert all("secrets" not in rel for rel in graph.nodes_by_rel)

    # Vizinhança de 2 saltos deve conectar 2026-12-01 -> TCC UTFPR -> HippoRAG / Aigis
    nb = graph.get_neighborhood("2026-12-01 (ter)", depth=2)
    assert nb["found"] is True
    stems = {n["stem"] for n in nb["neighborhood"]}
    assert "TCC UTFPR" in stems
    assert "HippoRAG" in stems

    # Snapshot compacto de humor (<= 320 chars / ~80 tokens)
    snapshot = graph.compile_mood_snapshot(max_chars=320)
    assert len(snapshot) <= 320
    assert "motivada" in snapshot
    assert "2026-12-02" in snapshot

    # Escrita segura em Aigis Brain + bloqueio de path traversal
    saved = graph.write_aigis_brain_note(
        rel_name="sintese_tcc",
        title="Síntese TCC",
        body="Conexão entre grafos locais e memória de longo prazo.",
        links=["TCC UTFPR", "HippoRAG"],
        source_notes=["TCC UTFPR.md"],
    )
    assert saved.exists()
    assert saved.parent.name == "Aigis Brain"
    saved_txt = saved.read_text(encoding="utf-8")
    assert "[[TCC UTFPR]]" in saved_txt
    assert "validated: false" in saved_txt

    with pytest.raises(ValueError):
        graph.write_aigis_brain_note("../fora_do_brain", "Invasão", "bloqueado")


def test_daily_notes_template_agnostic_and_tasks(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    daily = vault / "Daily Notes"
    daily.mkdir(parents=True)
    cfg_path = tmp_path / "obsidian_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "vault_path": str(vault),
                "daily_notes_rel_path": "Daily Notes",
                "daily_notes_regex": r"^(\d{4}-\d{2}-\d{2})\s*\([^)]+\)$",
            }
        ),
        encoding="utf-8",
    )

    (daily / "2026-12-02 (Wednesday).md").write_text(
        "---\nmood: calm and focused\nenergy: 7/10\n---\n\n"
        "## Today's Priority\nFinish parser refactor.\n\n"
        "## Checklist\n- [ ] Write unit tests\n- [x] Remove hardcoded Log TCC\n",
        encoding="utf-8",
    )

    graph = ObsidianGraphIndex(config_path=cfg_path)
    win = graph.get_daily_notes_window(days=7)
    latest = win["daily"][-1]
    assert latest["humor"] == "calm and focused"
    assert latest["energia"] == "7/10"
    assert "Finish parser refactor." in latest["foco"]
    assert "Today's Priority" in latest["sections"]
    assert latest["tasks"]["open"] == ["Write unit tests"]
    assert latest["tasks"]["done"] == ["Remove hardcoded Log TCC"]


def test_daily_schema_discovery_closed_set_and_caching(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    daily = vault / "Daily Notes"
    daily.mkdir(parents=True)
    cfg_path = tmp_path / "obsidian_config.json"
    cfg_path.write_text(json.dumps({"vault_path": str(vault)}), encoding="utf-8")

    (daily / "2026-12-02 (Wednesday).md").write_text(
        "---\nvibe_do_dia: produtiva\nbateria: 80%\n---\n\n"
        "## Agenda do Dia\nEstudar compiladores.\n\n"
        "## Diário Pessoal\nDia tranquilo.\n",
        encoding="utf-8",
    )

    mock_create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "mood_keys": ["vibe_do_dia", "chave_alucinada"],
                                "energy_keys": ["bateria"],
                                "focus_sections": ["Agenda do Dia", "Seção Inexistente"],
                                "reflection_sections": ["Diário Pessoal"],
                            }
                        )
                    )
                )
            ]
        )
    )
    fake_router = SimpleNamespace(
        is_local_llm_available=AsyncMock(return_value=True),
        get_local_route=lambda task_type="fast": SimpleNamespace(
            client=SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create))
            ),
            model="qwen-coder",
        ),
    )

    graph = ObsidianGraphIndex(config_path=cfg_path)
    discovered = asyncio.run(graph.discover_daily_schema_once(router=fake_router))
    assert discovered is not None
    assert discovered["mood_keys"] == ["vibe_do_dia"]
    assert discovered["energy_keys"] == ["bateria"]
    assert discovered["focus_sections"] == ["Agenda do Dia"]
    assert "chave_alucinada" not in discovered["mood_keys"]
    assert "Seção Inexistente" not in discovered["focus_sections"]
    assert mock_create.await_count == 1

    # Segunda execução com mesmo template deve usar cache em disco sem chamar LLM
    graph_reloaded = ObsidianGraphIndex(config_path=cfg_path)
    cached = asyncio.run(graph_reloaded.discover_daily_schema_once(router=fake_router))
    assert cached == discovered
    assert mock_create.await_count == 1

    win = graph_reloaded.get_daily_notes_window(days=7)
    latest = win["daily"][-1]
    assert latest["humor"] == "produtiva"
    assert latest["energia"] == "80%"
    assert latest["foco"] == "Estudar compiladores."


def test_daily_notes_freeform_prose_fallback(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    daily = vault / "Daily Notes"
    daily.mkdir(parents=True)
    cfg_path = tmp_path / "obsidian_config.json"
    cfg_path.write_text(json.dumps({"vault_path": str(vault)}), encoding="utf-8")

    (daily / "2026-12-02 (Wednesday).md").write_text(
        "Hoje acordei meio cansada depois de debugar Vulkan, mas consegui fechar os testes do módulo novo e fiquei aliviada.",
        encoding="utf-8",
    )

    graph = ObsidianGraphIndex(config_path=cfg_path)
    snapshot = graph.compile_mood_snapshot(max_chars=320)
    assert snapshot.startswith("Daily(2026-12-02):")
    assert len(snapshot) <= 320
    assert "debugar Vulkan" in snapshot


def test_cached_mood_snapshot_is_o1_and_client_strips_passive_daily_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.client import should_enable_tools, strip_passive_blocks

    vault = tmp_path / "vault"
    vault.mkdir()
    cfg_path = tmp_path / "obsidian_config.json"
    cfg_path.write_text(json.dumps({"vault_path": str(vault)}), encoding="utf-8")

    mood_cache = tmp_path / "daily_mood_cache.json"
    mood_cache.write_text(
        json.dumps(
            {
                "2026-12-09": {"mtime": 1.0, "mood": "focada", "energy": "7/10", "focus": "TCC"},
                "2026-12-10": {"mtime": 2.0, "mood": "animada", "energy": "8/10", "focus": "RAG"},
            }
        ),
        encoding="utf-8",
    )

    graph = ObsidianGraphIndex(vault_path=vault, config_path=cfg_path, mood_cache_path=mood_cache)

    def _forbidden_build_index():
        raise AssertionError("get_cached_mood_snapshot não deve chamar build_index()!")

    monkeypatch.setattr(graph, "build_index", _forbidden_build_index)

    snap1 = graph.get_cached_mood_snapshot(max_chars=320, ttl_seconds=300.0)
    assert "animada" in snap1
    assert "2026-12-10" in snap1

    # Hit de cache TTL em memória mesmo se o arquivo em disco sumir
    mood_cache.unlink()
    snap2 = graph.get_cached_mood_snapshot(max_chars=320, ttl_seconds=300.0)
    assert snap2 == snap1

    # strip_passive_blocks deve remover bloco passivo com palavras como "email" sem ativar tools
    injected = (
        "[Contexto Diário Recente (Obsidian — referência passiva)]: "
        "Daily(2026-12-10): humor=calma | foco=ler email [Fim do Contexto Diário]\n\n"
        "[Mensagem Atual do Usuário]:\nboa noite, tudo bem?"
    )
    assert strip_passive_blocks(injected) == "boa noite, tudo bem?"
    assert should_enable_tools(injected) is False
    assert should_enable_tools("checa minha nota diária no obsidian") is True
