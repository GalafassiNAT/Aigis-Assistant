"""Testes unitários e de integração da Fase 1: SystemAtlas, ActivityWatcher, TemporalStateLedger e Proatividade."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import client as core_client  # noqa: E402
from core.bus import CH_PROACTIVE_ALERTS  # noqa: E402
from core.proactive_hub import ProactiveLifeHub  # noqa: E402
from core.temporal_state import TemporalStateLedger  # noqa: E402
from memory.storage import MemoryStorage  # noqa: E402
from perception.activity_watcher import ActivityWatcher, classify_window  # noqa: E402
from perception.system_atlas import SystemAtlas  # noqa: E402


class _FakeBus:
    def __init__(self) -> None:
        self.states: dict[str, Any] = {}
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def set_state(self, key: str, value: Any, expire_seconds: int | None = None) -> bool:
        self.states[key] = value
        return True

    async def get_state(self, key: str) -> Any:
        return self.states.get(key)

    async def publish(self, channel: str, payload: dict[str, Any]) -> int:
        self.published.append((channel, payload))
        return 1

    async def publish_proactive_alert(self, payload: dict[str, Any]) -> str:
        self.published.append((CH_PROACTIVE_ALERTS, payload))
        return f"mock-{len(self.published)}"


class _FakeStorageForWatcher:
    def __init__(self) -> None:
        self.saved_sessions: list[dict[str, Any]] = []

    async def add_activity_session(self, **kwargs: Any) -> int:
        self.saved_sessions.append(kwargs)
        return len(self.saved_sessions)


def test_system_atlas_live_machine_tree_and_ripgrep():
    atlas = SystemAtlas.get_instance()

    machine = atlas.inspect_machine_state(top_n_procs=5)
    assert machine["success"] is True
    assert "cpu_percent" in machine
    assert machine["memory"]["total_gib"] > 0
    assert len(machine["top_processes"]) <= 5
    assert isinstance(machine["docker_containers"], list)

    tree = atlas.inspect_directory_tree(str(ROOT), max_depth=2, max_entries=60)
    assert tree["success"] is True
    assert tree["total_found"] > 0
    assert any("core" in e for e in tree["entries"])

    search = atlas.search_codebase("class ModelRouter", root=str(ROOT), file_glob="*.py", max_matches=15)
    assert search["success"] is True
    assert search["total_matches"] >= 1
    assert any("model_router.py" in m["file"] for m in search["matches"])

    projects = atlas.build_projects_atlas()
    assert projects["success"] is True
    assert projects["project_count"] >= 1
    assert any(p["name"] == "Aigis-Assistant" and p["is_git"] for p in projects["projects"])


def test_activity_watcher_classification_and_session_threshold():
    # Classificação determinística e portável sem hardcodes pessoais
    assert classify_window(
        "code",
        "client.py — Aigis-Assistant",
        custom_rules=[],
        known_projects=(("aigis-assistant", "Aigis-Assistant"),),
    ) == (
        "desenvolvimento",
        "Aigis-Assistant",
        True,
    )
    cat_st, proj_st, prod_st = classify_window(
        "obsidian", "Arquitetura de Sistemas - Resumo", custom_rules=[]
    )
    assert (cat_st, prod_st) == ("estudo", True)
    assert "Obsidian" in proj_st

    assert classify_window(
        "firefox",
        "Two Sum - Algoritmos",
        custom_rules=[],
        habit_keywords=(("algoritmos", "Algoritmos"),),
    ) == (
        "habito",
        "Algoritmos",
        True,
    )
    assert classify_window("firefox", "Deck de Revisão - Anki", custom_rules=[]) == (
        "habito",
        "Anki",
        True,
    )
    assert classify_window(
        "firefox", "YouTube — Aula Sistemas Distribuídos MIT", custom_rules=[]
    ) == ("estudo", "YouTube Estudo", True)
    assert classify_window("firefox", "YouTube — Lo-fi Beats", custom_rules=[]) == (
        "lazer",
        "YouTube",
        False,
    )
    assert classify_window("discord", "#aigis-agenda — Discord", custom_rules=[]) == (
        "comunicacao",
        "Discord",
        False,
    )

    # Limiar de 15s contra Alt-Tab rápido
    async def _run_watcher_flow():
        fake_storage = _FakeStorageForWatcher()
        fake_bus = _FakeBus()
        watcher = ActivityWatcher(
            storage=fake_storage,
            bus=fake_bus,
            user_id="test:pytest_watcher",
            min_session_seconds=15,
        )
        watcher._custom_rules = []
        t0 = datetime.now().astimezone()

        # Bloco 1: 5s no Discord (< 15s -> NÃO grava no Postgres)
        await watcher.handle_window_change("discord", "#geral", workspace="1", now=t0)
        await watcher.handle_window_change(
            "code", "temporal_state.py — Aigis-Assistant", workspace="2", now=t0 + timedelta(seconds=5)
        )
        assert len(fake_storage.saved_sessions) == 0

        # Mesma categoria/projeto/app no VS Code -> estende bloco sem criar nova linha
        await watcher.handle_window_change(
            "code", "system_atlas.py — Aigis-Assistant", workspace="2", now=t0 + timedelta(seconds=20)
        )
        assert len(fake_storage.saved_sessions) == 0

        # Bloco 2 encerra após 30s (>= 15s -> GRAVA no Postgres)
        await watcher.handle_window_change(
            "obsidian", "TCC Proposta", workspace="3", now=t0 + timedelta(seconds=35)
        )
        assert len(fake_storage.saved_sessions) == 1
        saved = fake_storage.saved_sessions[0]
        assert saved["project"] == "Aigis-Assistant"
        assert saved["duration_seconds"] == 30
        assert fake_bus.states["current_activity"]["category"] == "estudo"

    asyncio.run(_run_watcher_flow())


def test_postgres_temporal_tables_and_ledger_roundtrip():
    storage = MemoryStorage()
    test_uid = "test:pytest_temporal"

    async def _run_roundtrip():
        await storage.ensure_temporal_tables()
        now = datetime.now().astimezone()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        session_start = max(day_start, now - timedelta(minutes=30))
        await storage.add_activity_session(
            app_class="code",
            window_title="temporal_state.py — Aigis-Assistant",
            category="desenvolvimento",
            project="Aigis-Assistant",
            started_at=session_start,
            ended_at=now,
            duration_seconds=1800,
            is_productive=True,
            user_id=test_uid,
        )

        t_done = await storage.add_or_update_task(
            title="Implementar Visão CPU", status="done", category="desenvolvimento", user_id=test_uid
        )
        t_prog = await storage.add_or_update_task(
            title="Validar Fase 1 Atlas", status="in_progress", category="desenvolvimento", user_id=test_uid
        )
        t_todo = await storage.add_or_update_task(
            title="Benchmark CPU-MoE Fase 2", status="todo", category="pesquisa", user_id=test_uid
        )
        assert t_done > 0 and t_prog > 0 and t_todo > 0

        upd = await storage.update_task_status(
            task_id=t_todo, status="todo", notes="Pronto para próxima etapa", user_id=test_uid
        )
        assert upd["success"] is True

        ledger = TemporalStateLedger(storage=storage, bus=_FakeBus())
        state = await ledger.compile_state(user_id=test_uid, force_refresh=True)
        assert state["past"]["activity_today"]["total_seconds"] >= 1800
        assert any(d["title"] == "Implementar Visão CPU" for d in state["past"]["completed_tasks"])
        assert any(p["title"] == "Validar Fase 1 Atlas" for p in state["present"]["in_progress_tasks"])
        assert any(td["title"] == "Benchmark CPU-MoE Fase 2" for td in state["future"]["todo_tasks"])

        block = ledger.render_prompt_block(state, max_chars=700)
        assert len(block) <= 700
        assert "- PASSADO (Hoje):" in block
        assert "- PRESENTE (Agora):" in block
        assert "- FUTURO (Próximos passos):" in block
        assert block.endswith("[Fim do Estado Temporal]")

    try:
        asyncio.run(_run_roundtrip())
    finally:
        with storage._get_connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM activity_sessions WHERE user_id = %s;", (test_uid,))
            cur.execute("DELETE FROM task_ledger WHERE user_id = %s;", (test_uid,))
            conn.commit()
        TemporalStateLedger.get_instance().invalidate_cache(test_uid)


def test_should_enable_tools_ignores_temporal_state_block():
    casual_with_temporal = (
        "[Relógio do Sistema: Terça, 24 de Novembro de 2026]\n"
        "[Estado Temporal & Operacional — Passado / Presente / Futuro]:\n"
        "- PASSADO (Hoje): desenvolvimento 1h20m | concluído: checar email e arquivo antigo\n"
        "- PRESENTE (Agora): foco em Aigis [desenvolvimento]\n"
        "- FUTURO (Próximos passos): agenda: revisar pasta e compromisso\n"
        "[Fim do Estado Temporal]\n\n"
        "[Mensagem Atual do Usuário]:\noi, tudo bem?"
    )
    assert core_client.should_enable_tools(casual_with_temporal) is False

    assert core_client.should_enable_tools("como está minha RAM e processos?") is True
    assert core_client.should_enable_tools("busca no código onde está o ModelRouter") is True
    assert core_client.should_enable_tools("adiciona tarefa revisar slides de SD") is True
    assert core_client.should_enable_tools("quanto tempo eu estudei hoje?") is True


def test_proactive_focus_drift_and_habit_recognition(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    fake_bus = _FakeBus()
    habits_file = tmp_path / "habits.json"
    habits_file.write_text(
        json.dumps(
            [
                {
                    "id": "pratica_algoritmica",
                    "name": "Prática Algorítmica",
                    "keywords": ["algoritmos", "prática"],
                    "start_hhmm": "21:50",
                    "end_hhmm": "22:15",
                    "weekdays_only": False,
                    "min_minutes": 15,
                    "channel": "aigis-agenda",
                }
            ]
        ),
        encoding="utf-8",
    )

    class _MockStorage:
        async def get_activity_summary(self, days: int = 1, user_id: str = "local:owner"):
            return {
                "by_project": {"Algoritmos": 1200, "Aigis-Assistant": 2400},  # 20 min de prática
                "total_seconds": 3600,
            }

    hub = ProactiveLifeHub(storage=_MockStorage(), habits_path=habits_file)
    hub.bus = fake_bus

    now = datetime.now().astimezone()
    fake_bus.states["current_activity"] = {
        "app_class": "firefox",
        "project": "YouTube",
        "category": "lazer",
        "started_at": (now - timedelta(minutes=25)).isoformat(),
        "updated_at": now.isoformat(),
    }

    async def _active_calendar(max_results: int = 5):
        return [
            {
                "id": "evt_sd_1",
                "title": "Estudo Sistemas Distribuídos",
                "date": (now - timedelta(minutes=30)).isoformat(),
                "end": (now + timedelta(minutes=30)).isoformat(),
            }
        ]

    monkeypatch.setattr(hub, "fetch_google_calendar_events", _active_calendar)

    # 1º disparo deve alertar desvio de foco; 2º respeita cooldown Redis
    assert asyncio.run(hub.check_focus_drift(drift_threshold_minutes=15)) is True
    assert len(fake_bus.published) == 1
    assert fake_bus.published[0][0] == CH_PROACTIVE_ALERTS
    assert "Estudo Sistemas Distribuídos" in fake_bus.published[0][1]["content"]
    assert asyncio.run(hub.check_focus_drift(drift_threshold_minutes=15)) is False

    # Testa reconhecimento automático de hábito configurado dinamicamente (>= 15 min às 22h)
    fake_bus.published.clear()
    fake_now_22h = now.replace(hour=22, minute=5, second=0, microsecond=0)

    class _FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fake_now_22h

    monkeypatch.setattr("core.proactive_hub.datetime", _FakeDatetime)
    asyncio.run(hub.check_autonomous_initiative())
    assert any("20 min" in p[1]["content"] and "Prática Algorítmica" in p[1]["content"] for p in fake_bus.published)
