"""Testes de grounding, proveniência e anti-bypass no Code Mode."""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.prompt_builder import load_system_prompt  # noqa: E402
from core.tool_parser import evaluate_hallucination_guard  # noqa: E402
from memory.rag_retriever import retrieve_hybrid_context  # noqa: E402


def test_system_prompt_documents_code_mode_and_feminine_persona() -> None:
    prompt = load_system_prompt(force_reload=True)
    assert "search_tools" in prompt
    assert "run_sandbox" in prompt
    assert "call_tool" in prompt
    assert "feminino" in prompt.lower()
    assert "Limites reais" in prompt
    assert len(prompt) < 7500  # system.md (~4.8k) + SOUL.md (<= 1.6k) + contexto inicial


def test_extract_discord_embeds_block() -> None:
    from interfaces.discord_bot import extract_discord_embeds_block

    fake_emb = SimpleNamespace(
        title="Perfil Exemplo",
        description="Resumo público da página",
        url="https://example.com/profile",
    )
    out = extract_discord_embeds_block([fake_emb])
    assert "[Fonte: preview público Discord Embed]" in out
    assert "Título: Perfil Exemplo" in out
    assert "Descrição: Resumo público da página" in out
    assert extract_discord_embeds_block([]) == ""


def test_guard_catches_url_scrape_lie_and_fake_templates() -> None:
    q = "Me diga o que você consegue extrair da URL https://example.com/profile"
    fake_promise = "Estou usando minhas ferramentas para acessar o perfil e realizar o scraping."
    directive = evaluate_hallucination_guard(q, fake_promise, executed_tools_count=0, code_mode_on=True)
    assert directive is not None
    assert "fetch_url" in directive

    fake_template = "Nome: Demo\nEmpregos anteriores: [Informações detalhadas sobre empregos]"
    d2 = evaluate_hallucination_guard("pode extrair tudo", fake_template, executed_tools_count=0, code_mode_on=True)
    assert d2 is not None

    # Depois que uma ferramenta executou de verdade, o guard não bloqueia
    assert evaluate_hallucination_guard(q, fake_promise, executed_tools_count=1, code_mode_on=True) is None

    # Bloqueia impressão literal de call_tool(...) em texto sem executar run_sandbox
    raw_block = "Vamos tentar isso?\n```python\ncall_tool('fetch_url', url='https://example.com')\n```"
    d3 = evaluate_hallucination_guard("tenta ai", raw_block, executed_tools_count=0, code_mode_on=True)
    assert d3 is not None and "run_sandbox" in d3


def test_rag_retriever_labels_provenance_source_and_date() -> None:
    dt = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)  # noqa: UP017

    class _FakeStorage:
        async def search_memories(self, vec, limit=6, min_similarity=0.28, user_id="local:owner"):
            return [SimpleNamespace(content="Fato episódico relevante", created_at=dt)]

        async def search_memories_lexical(self, query, limit=6, user_id="local:owner"):
            return []

        async def search_triplets_lexical(self, query, limit=8, user_id="local:owner"):
            return [
                SimpleNamespace(
                    subject="Aigis",
                    predicate="usa",
                    object="Code Mode",
                    created_at=dt,
                    source="dialogue",
                )
            ]

        async def get_all_triplets(self, user_id="local:owner"):
            return []

    ctx = asyncio.run(
        retrieve_hybrid_context("Aigis Code Mode", _FakeStorage(), "u1", embedding_fn=lambda q: [0.1])
    )
    assert "(fato de 2026-12-01, fonte: dialogue)" in ctx
    assert "(lembrança de 2026-12-01)" in ctx
    assert "[Memória:" not in ctx
