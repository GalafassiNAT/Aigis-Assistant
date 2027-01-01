"""Testes da fachada `tools/system.py` e helpers de configuração externa (Etapa R2)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory.seed_loader import (  # noqa: E402
    DEFAULT_PROACTIVE_TOPICS,
    DEFAULT_URGENT_EMAIL_KEYWORDS,
    load_proactive_topics,
    load_urgent_email_keywords,
)
from tools import system as tools_facade  # noqa: E402
from tools.google_workspace import _get_category_color  # noqa: E402


def test_tools_facade_exports_all_25_schemas_and_callables():
    schemas = tools_facade.ALL_TOOL_SCHEMAS
    avail = tools_facade.AVAILABLE_TOOLS

    assert len(schemas) == 28
    schema_names = [s["function"]["name"] for s in schemas]
    assert len(schema_names) == len(set(schema_names))

    for name in schema_names:
        assert name in avail, f"Schema '{name}' ausente em AVAILABLE_TOOLS"
        assert callable(avail[name]), f"Tool '{name}' não é callable"

    # Alias legado preservado
    assert avail["remember_fact"] is avail["remember_facts"]
    assert len(avail) == 29


def test_google_workspace_category_color():
    assert _get_category_color("Reunião", user_color="verde") == "2"
    assert _get_category_color("Reunião", user_color="11") == "11"
    assert _get_category_color("Revisão de código") == "3"
    assert _get_category_color("Deadline de entrega") == "11"
    assert _get_category_color("Evento genérico") == "9"


def test_urgent_email_keywords_defaults_seed_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("AIGIS_URGENT_EMAIL_KEYWORDS", raising=False)
    missing = tmp_path / "missing_seed.json"
    assert load_urgent_email_keywords(seed_path=missing) == DEFAULT_URGENT_EMAIL_KEYWORDS

    seed_file = tmp_path / "user_seed.json"
    seed_file.write_text(
        json.dumps({"urgent_email_keywords": ["Fatura", "Contrato", "fatura", "  "]}),
        encoding="utf-8",
    )
    assert load_urgent_email_keywords(seed_path=seed_file) == ("fatura", "contrato")

    monkeypatch.setenv("AIGIS_URGENT_EMAIL_KEYWORDS", "Incidente, P0, incidente")
    assert load_urgent_email_keywords(seed_path=seed_file) == ("incidente", "p0")


def test_proactive_topics_defaults_seed_invalid_regex_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("AIGIS_PROACTIVE_TOPICS", raising=False)
    missing = tmp_path / "missing_seed.json"
    assert load_proactive_topics(seed_path=missing) == DEFAULT_PROACTIVE_TOPICS

    seed_file = tmp_path / "user_seed.json"
    seed_file.write_text(
        json.dumps({"proactive_topics": [r"\bprojeto\b", "[unclosed", r"\bprojeto\b"]}),
        encoding="utf-8",
    )
    loaded = load_proactive_topics(seed_path=seed_file)
    assert loaded == [r"\bprojeto\b", r"\[unclosed"]

    monkeypatch.setenv("AIGIS_PROACTIVE_TOPICS", r"\brobotica\b, C++")
    assert load_proactive_topics(seed_path=seed_file) == [r"\brobotica\b", r"C\+\+"]


def test_get_workspace_snapshot_cache_miss_runs_asyncio_to_thread():
    fake_bus = SimpleNamespace(get_state=AsyncMock(return_value=None))
    fake_hub_instance = MagicMock()
    fake_hub_instance.build_workspace_snapshot.return_value = {
        "summary_text": "Projetos: demo",
        "projects": ["demo"],
    }

    with (
        patch("core.bus.EventBus.get_instance", return_value=fake_bus),
        patch("core.workspace_hub.WorkspaceHub", return_value=fake_hub_instance),
    ):
        raw = asyncio.run(tools_facade.get_workspace_snapshot())

    data = json.loads(raw)
    assert data["success"] is True
    assert data["summary_text"] == "Projetos: demo"
    fake_hub_instance.build_workspace_snapshot.assert_called_once()
