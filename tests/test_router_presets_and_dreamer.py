"""Testes unitários para Presets Router Mode (`ModelRouter`) e `IdleDreamer` (0% GPU)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.model_router import ModelRouter
from memory.idle_dreamer import IdleDreamer


def test_model_router_preset_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLAMA_ROUTER_PRESETS_ENABLED", "true")
    monkeypatch.setenv("LLAMA_MODEL_ALIAS", "qwen-coder")
    monkeypatch.setenv("LLAMA_DEEP_PRESET", "aigis-deep")
    monkeypatch.setenv("LLAMA_THINK_PRESET", "aigis-think")

    router = ModelRouter()
    assert router.resolve_local_preset("oi tudo bem") == ("qwen-coder", "primary_local")
    assert router.resolve_local_preset("!deep analise a arquitetura do TCC") == (
        "aigis-deep",
        "local_preset_deep",
    )
    assert router.resolve_local_preset("!think reflita sobre isso") == (
        "aigis-think",
        "local_preset_think",
    )
    assert router.resolve_local_preset("", task_type="dream") == (
        "aigis-think",
        "local_preset_think",
    )
    assert router.resolve_local_preset("", task_type="curiosity") == (
        "aigis-deep",
        "local_preset_deep",
    )


def test_obsidian_curiosity_scanner_tracks_unread_and_updated(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    reflections = tmp_path / "reflections"
    vault.mkdir()
    (vault / ".obsidian").mkdir()
    (vault / ".obsidian" / "ignored.md").write_text("x" * 100, encoding="utf-8")

    note1 = vault / "estudos_tcc.md"
    note1.write_text("# TCC UTFPR\nPesquisa sobre MoE hibrido em 8GB VRAM com quantizacao.", encoding="utf-8")
    note2 = vault / "rotina_mandarim.md"
    note2.write_text("# Mandarim\nEstudando caracteres HSK3 e escuta ativa todos os dias.", encoding="utf-8")

    dreamer = IdleDreamer(vault_path=vault, reflections_dir=reflections)
    first_scan = dreamer.scan_obsidian_curiosity(max_notes=2)
    assert len(first_scan) == 2
    assert all(item["status"] == "unread" for item in first_scan)

    # Sem novas alterações, não repete as mesmas notas
    second_scan = dreamer.scan_obsidian_curiosity(max_notes=2)
    assert second_scan == []

    # Nota nova descoberta depois
    note3 = vault / "ideias_jogos.md"
    note3.write_text("# Ideias\nPensando em estudar shaders Vulkan e otimizacao de memoria.", encoding="utf-8")
    third_scan = dreamer.scan_obsidian_curiosity(max_notes=2)
    assert len(third_scan) == 1
    assert third_scan[0]["relative_path"] == "ideias_jogos.md"
    assert third_scan[0]["status"] == "unread"


def test_idle_dreamer_boredom_persists_reflection_and_emits_proactive_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = tmp_path / "vault"
    reflections = tmp_path / "reflections"
    vault.mkdir()
    (vault / "nota_nova.md").write_text(
        "# Sistemas Distribuidos\nAnotacoes sobre Raft, consenso e filas duraveis em Redis Streams.",
        encoding="utf-8",
    )

    fake_bus = SimpleNamespace(
        get_client=AsyncMock(return_value=SimpleNamespace(set=AsyncMock(return_value=True))),
        get_state=AsyncMock(return_value=None),
        publish_proactive_alert=AsyncMock(return_value="1-0"),
    )

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "summary": "A usuária conectou Raft com Redis Streams.",
                            "connections": ["Sistemas Distribuídos <-> core/bus.py"],
                            "user_insights": ["Interesse forte em tolerância a falhas."],
                            "proactive_question": "Vi suas notas sobre Raft — quer conectar isso ao capítulo de mensageria do TCC?",
                        }
                    )
                )
            )
        ]
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=fake_response))
        )
    )
    fake_router = SimpleNamespace(
        is_local_llm_available=AsyncMock(return_value=True),
        get_local_route=lambda task_type="fast": SimpleNamespace(
            client=fake_client, model="aigis-deep"
        ),
    )

    dreamer = IdleDreamer(
        bus=fake_bus,  # type: ignore[arg-type]
        router=fake_router,  # type: ignore[arg-type]
        vault_path=vault,
        reflections_dir=reflections,
    )
    monkeypatch.setattr(dreamer, "is_gpu_free_for_idle_work", lambda: (True, "gpu_free"))

    entry = asyncio.run(dreamer.run_boredom_curiosity_cycle())
    assert entry is not None
    assert entry["source"] == "idle_reflection"
    assert entry["validated"] is False
    assert entry["model"] == "aigis-deep"
    assert dreamer.journal_path.exists()

    saved = json.loads(dreamer.journal_path.read_text(encoding="utf-8").splitlines()[0])
    assert saved["cycle_type"] == "boredom_curiosity"
    assert saved["notes_sampled"] == ["nota_nova.md"]

    fake_bus.publish_proactive_alert.assert_awaited_once()
    payload = fake_bus.publish_proactive_alert.call_args.args[0]
    assert payload["type"] == "idle_curiosity_question"
    assert payload["target_adapter"] == "discord"
    assert payload["metadata"]["validated"] is False


def test_idle_dreamer_blocks_when_user_recently_active_or_gtt_spillover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime, timezone

    recent_bus = SimpleNamespace(
        get_state=AsyncMock(
            return_value={"timestamp": datetime.now(timezone.utc).isoformat()}
        ),
    )
    dreamer = IdleDreamer(
        bus=recent_bus,  # type: ignore[arg-type]
        vault_path=tmp_path,
        reflections_dir=tmp_path / "reflections",
    )
    ok_inactive, reason_inactive = asyncio.run(dreamer.is_user_inactive())
    assert ok_inactive is False
    assert reason_inactive.startswith("user_recently_active:")

    monkeypatch.setattr(IdleDreamer, "_read_amd_gtt_used_mib", classmethod(lambda cls: 2400.0))
    ok_gpu, reason_gpu = dreamer.is_gpu_free_for_idle_work()
    assert ok_gpu is False
    assert reason_gpu.startswith("gtt_spillover:")
