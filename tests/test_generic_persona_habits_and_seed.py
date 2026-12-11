"""Testes da Etapa 1: desacoplamento de PII/hardcodes, semente opcional e descoberta dinâmica."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import client as core_client  # noqa: E402
from core.context import ContextManager, UserContext  # noqa: E402
from core.persona import PersonaManager  # noqa: E402
from core.proactive_hub import ProactiveLifeHub  # noqa: E402
from core.workspace_hub import WorkspaceHub  # noqa: E402
from memory.seed_loader import apply_seed_to_memory, load_tracked_habits, load_user_seed  # noqa: E402
from perception.activity_watcher import (  # noqa: E402
    classify_window,
    clear_project_cache,
    discover_local_projects,
)


class _FakeBus:
    def __init__(self) -> None:
        self.states: dict[str, Any] = {}
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def set_state(self, key: str, value: Any, expire_seconds: int | None = None) -> bool:
        self.states[key] = value
        return True

    async def get_state(self, key: str) -> Any:
        return self.states.get(key)

    async def publish_proactive_alert(self, payload: dict[str, Any]) -> None:
        self.published.append(("aigis:proactive_alerts", payload))


def test_zero_seed_graceful_boot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AIGIS_OWNER_NAME", raising=False)
    monkeypatch.delenv("AIGIS_OWNER_NICK", raising=False)
    monkeypatch.delenv("AIGIS_HONORIFIC", raising=False)
    monkeypatch.setenv("AIGIS_USER_SEED_PATH", str(tmp_path / "missing_seed.json"))
    monkeypatch.setenv("AIGIS_HABITS_PATH", str(tmp_path / "missing_habits.json"))

    core_client.invalidate_system_prompt_cache()
    assert load_user_seed() == {}
    assert load_tracked_habits() == []

    prompt = core_client.load_system_prompt(force_reload=True)
    assert "Aigis" in prompt
    assert "natanael" not in prompt.lower()
    assert "rlos" not in prompt.lower()
    assert "Perfil inicial neutro" in prompt

    pm = PersonaManager(state_path=tmp_path / "persona.json")
    state = pm.load_state()
    assert state["honorific"] == ""
    assert "natanael" not in json.dumps(state, ensure_ascii=False).lower()


def test_custom_seed_prefix_kv_determinism_and_safe_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_file = tmp_path / "user_seed.json"
    seed_file.write_text(
        json.dumps(
            {
                "owner_name": "Marina",
                "preferred_nick": "mari_dev",
                "honorific": "comandante",
                "hardware_summary": "Workstation Ryzen + 8GB GPU {custom}",
                "active_projects": ["AtlasCore"],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("AIGIS_OWNER_NAME", raising=False)
    monkeypatch.delenv("AIGIS_OWNER_NICK", raising=False)
    monkeypatch.delenv("AIGIS_HONORIFIC", raising=False)

    prompt_1 = core_client.load_system_prompt(seed_path=seed_file)
    prompt_2 = core_client.load_system_prompt(seed_path=seed_file)
    assert hashlib.sha256(prompt_1.encode("utf-8")).hexdigest() == hashlib.sha256(
        prompt_2.encode("utf-8")
    ).hexdigest()
    assert "Marina" in prompt_1
    assert "mari_dev" in prompt_1
    assert "AtlasCore" in prompt_1

    # Garantir que chaves literais `{custom}` no prompt/seed não disparam KeyError
    cm = ContextManager(user=UserContext(user_id="local:marina", name="Marina"))
    cm.set_system_prompt(prompt_1)
    assert "Marina" in cm.messages[0]["content"]
    assert "{custom}" in cm.messages[0]["content"]


def test_apply_seed_to_memory_is_idempotent(tmp_path: Path) -> None:
    seed_file = tmp_path / "seed.json"
    seed_file.write_text(
        json.dumps(
            {
                "owner_name": "Alex",
                "honorific": "parceiro",
                "relationship_summary": "Co-piloto em sistemas distribuídos.",
                "shared_vocabulary": ["Obsidian", "Compiler"],
                "initial_habits": [
                    {
                        "id": "anki_diario",
                        "name": "Revisão Anki",
                        "keywords": ["anki"],
                        "start_hhmm": "08:00",
                        "end_hhmm": "09:00",
                    }
                ],
                "initial_facts": [
                    {"subject": "Alex", "predicate": "trabalha_em", "object": "CompilerX"}
                ],
            }
        ),
        encoding="utf-8",
    )

    class _FakeStorage:
        def __init__(self) -> None:
            self.triplets: list[Any] = []

        async def get_all_triplets(self, user_id: str = "local:owner"):
            return list(self.triplets)

        async def add_triplet(self, subject: str, predicate: str, object_: str, user_id: str = "local:owner"):
            self.triplets.append(
                SimpleNamespace(subject=subject, predicate=predicate, object=object_)
            )
            return len(self.triplets)

    storage = _FakeStorage()
    persona_file = tmp_path / "persona.json"
    habits_file = tmp_path / "habits.json"

    res1 = asyncio.run(
        apply_seed_to_memory(
            seed_path=seed_file,
            storage=storage,
            persona_path=persona_file,
            habits_path=habits_file,
            user_id="local:alex",
        )
    )
    res2 = asyncio.run(
        apply_seed_to_memory(
            seed_path=seed_file,
            storage=storage,
            persona_path=persona_file,
            habits_path=habits_file,
            user_id="local:alex",
        )
    )

    assert res1["seeded"] is True
    assert res1["habits_added"] == 1
    assert res1["facts_added"] == 1
    assert res2["habits_added"] == 0
    assert res2["facts_added"] == 0
    assert len(storage.triplets) == 1
    habits = json.loads(habits_file.read_text(encoding="utf-8"))
    assert len(habits) == 1
    vocab = json.loads(persona_file.read_text(encoding="utf-8"))["shared_vocabulary"]
    assert vocab.count("Obsidian") == 1
    assert "Compiler" in vocab


def test_proactive_generic_habits_window_and_early_calendar_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bus = _FakeBus()
    habits_file = tmp_path / "habits.json"
    habits_file.write_text(
        json.dumps(
            [
                {
                    "id": "piano_diario",
                    "name": "Prática de Piano",
                    "keywords": ["piano", "partitura"],
                    "start_hhmm": "19:00",
                    "end_hhmm": "19:30",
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
            return {"by_project": {"Piano": 600}, "total_seconds": 600}  # 10 min < 15 min

    hub = ProactiveLifeHub(storage=_MockStorage(), habits_path=habits_file)
    hub.bus = fake_bus

    # Teste 1: Dentro da janela do hábito genérico (19:15)
    t_1915 = datetime(2026, 12, 10, 19, 15).astimezone()

    class _DT1915(datetime):
        @classmethod
        def now(cls, tz=None):
            return t_1915

    monkeypatch.setattr("core.proactive_hub.datetime", _DT1915)
    asyncio.run(hub.check_autonomous_initiative())
    assert len(fake_bus.published) == 1
    assert "Prática de Piano" in fake_bus.published[0][1]["content"]

    # Teste 2: Check de madrugada (23:40 quinta) citando evento matinal real do Google Calendar
    fake_bus.published.clear()
    t_2340 = datetime(2026, 12, 10, 23, 40).astimezone()

    class _DT2340(datetime):
        @classmethod
        def now(cls, tz=None):
            return t_2340

    async def _early_calendar(max_results: int = 3):
        return [{"title": "Daily Standup", "date": "2026-12-11T08:15:00-03:00"}]

    monkeypatch.setattr("core.proactive_hub.datetime", _DT2340)
    monkeypatch.setattr(hub, "fetch_google_calendar_events", _early_calendar)
    asyncio.run(hub.check_autonomous_initiative())
    assert len(fake_bus.published) == 1
    sleep_msg = fake_bus.published[0][1]["content"]
    assert "Daily Standup" in sleep_msg
    assert "08:15" in sleep_msg
    assert "mandarim" not in sleep_msg.lower()


def test_workspace_hub_dynamic_obsidian_topics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault = tmp_path / "Vault"
    (vault / "Aigis Brain").mkdir(parents=True)
    (vault / "Notas").mkdir(parents=True)

    (vault / "Notas" / "Arquitetura.md").write_text(
        "#sistemas #rust\nNota central de arquitetura.\n", encoding="utf-8"
    )
    (vault / "Notas" / "Kernel.md").write_text(
        "#rust\nEstudando [[Arquitetura]].\n", encoding="utf-8"
    )
    (vault / "Notas" / "Banco.md").write_text(
        "#sistemas\nIntegração com [[Arquitetura]].\n", encoding="utf-8"
    )
    (vault / "Aigis Brain" / "Interna.md").write_text(
        "#secreto_brain\nReflexão privada [[Arquitetura]].\n", encoding="utf-8"
    )

    monkeypatch.setenv("OBSIDIAN_CONFIG_PATH", str(tmp_path / "obs_cfg.json"))
    hub = WorkspaceHub(vault_path=vault, projects_path=tmp_path / "NoProjects")
    topics = hub.scan_user_topics_and_studies()

    joined = "\n".join(topics)
    assert "#rust" in joined or "#sistemas" in joined
    assert "Hub: Arquitetura (3 conexões)" in topics
    assert "secreto_brain" not in joined


def test_activity_watcher_auto_discovers_git_projects(tmp_path: Path) -> None:
    clear_project_cache()
    proj_root = tmp_path / "Projects"
    (proj_root / "MeuProjeto" / ".git").mkdir(parents=True)
    (proj_root / "PastaSemGit").mkdir(parents=True)

    discovered = discover_local_projects(proj_root)
    assert ("meuprojeto", "MeuProjeto") in discovered
    assert all("pastasemgit" not in slug for slug, _ in discovered)

    assert classify_window(
        "code",
        "main.py — MeuProjeto",
        custom_rules=[],
        known_projects=discovered,
    ) == ("desenvolvimento", "MeuProjeto", True)


def test_recuperar_contexto_memoria_skips_greetings_and_matches_dynamically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeStorage:
        calls = 0

        async def get_all_triplets(self, user_id: str = "local:owner"):
            _FakeStorage.calls += 1
            return [
                SimpleNamespace(subject="Marina", predicate="usa", object="Neovim"),
                SimpleNamespace(subject="AtlasCore", predicate="linguagem", object="Rust"),
            ]

        async def search_memories(self, query_vec, limit: int = 3, min_similarity: float = 0.30, user_id: str = "local:owner"):
            return [SimpleNamespace(content="Marina prefere testes unitários rápidos.")]

    import memory.embeddings as emb_mod
    import memory.storage as storage_mod

    monkeypatch.setattr(storage_mod, "MemoryStorage", lambda: _FakeStorage())
    monkeypatch.setattr(emb_mod, "get_embedding", lambda q: [0.1, 0.2])

    # Saudação trivial não deve tocar DB nem embeddings
    assert asyncio.run(core_client.recuperar_contexto_memoria("oi, tudo bem", user_id="local:marina")) == ""
    assert _FakeStorage.calls == 0

    # Pergunta substantiva com termo arbitrário ("rust") faz match lexical dinâmico sem lista fixa
    ctx = asyncio.run(
        core_client.recuperar_contexto_memoria("como estamos usando rust no backend?", user_id="local:marina")
    )
    assert _FakeStorage.calls == 1
    assert "AtlasCore -> linguagem -> Rust" in ctx
    assert "Neovim" not in ctx
    assert "Marina prefere testes unitários rápidos." in ctx
