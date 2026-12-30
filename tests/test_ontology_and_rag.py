"""Testes do Bloco C & Etapa R1: micro-ontologia bi-temporal, RAG híbrido RRF e modularização."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.code_mode import search_tools  # noqa: E402
from memory.ontology import canonicalize_predicate, normalize_triplet, should_supersede  # noqa: E402
from memory.rag_retriever import (  # noqa: E402
    recency_factor,
    reciprocal_rank_fusion,
    retrieve_hybrid_context,
)
from memory.storage import MemoryStorage  # noqa: E402


def test_ontology_canonicalizes_predicates_and_single_value_rules() -> None:
    assert canonicalize_predicate("trabalhando_em") == "desenvolve"
    assert canonicalize_predicate("criou") == "desenvolve"
    assert canonicalize_predicate("linguagem") == "usa"
    assert canonicalize_predicate("Gosta de!") == "prefere"
    assert canonicalize_predicate("relacao_totalmente_inedita") == "relacionado_a"

    subj, pred, obj, raw = normalize_triplet("  Usuário ", "Trabalha em", " Aigis ")
    assert (subj, pred, obj, raw) == ("Usuário", "desenvolve", "Aigis", "Trabalha em")

    assert should_supersede("mora_em") is True
    assert should_supersede("meta_atual") is True
    assert should_supersede("usa") is False


def test_reciprocal_rank_fusion_and_recency_decay() -> None:
    now = datetime.now(timezone.utc)  # noqa: UP017
    m_fresh = SimpleNamespace(content="decisão recente", created_at=now - timedelta(hours=2))
    m_old = SimpleNamespace(content="decisão antiga", created_at=now - timedelta(days=180))
    m_both = SimpleNamespace(content="match nos dois", created_at=now - timedelta(days=1))

    fused = reciprocal_rank_fusion(
        [m_old, m_both],
        [m_both, m_fresh],
        key_fn=lambda m: m.content,
        score_multiplier_fn=lambda m: recency_factor(m.created_at),
    )
    assert fused[0][1].content == "match nos dois"
    assert recency_factor(now) > recency_factor(now - timedelta(days=90))


def test_retrieve_hybrid_context_skips_greetings_and_fuses_sources() -> None:
    class _FakeHybridStorage:
        async def search_memories(self, vec, limit=6, min_similarity=0.28, user_id="local:owner"):
            return [SimpleNamespace(content="Memória semântica sobre arquitetura.", created_at=None)]

        async def search_memories_lexical(self, query, limit=6, user_id="local:owner"):
            return [
                SimpleNamespace(content="Memória semântica sobre arquitetura.", created_at=None),
                SimpleNamespace(content="Match lexical exato de RapidVideOCR.", created_at=None),
            ]

        async def search_triplets_lexical(self, query, limit=8, user_id="local:owner"):
            return [SimpleNamespace(subject="Aigis", predicate="usa", object="pgvector")]

        async def get_all_triplets(self, user_id="local:owner"):
            return []

    st = _FakeHybridStorage()
    assert asyncio.run(retrieve_hybrid_context("oi tudo bem", st, "u1", embedding_fn=lambda q: [0.1])) == ""

    ctx = asyncio.run(
        retrieve_hybrid_context("arquitetura RapidVideOCR", st, "u1", embedding_fn=lambda q: [0.1])
    )
    assert "Aigis -> usa -> pgvector" in ctx
    assert "Memória semântica sobre arquitetura." in ctx
    assert "Match lexical exato de RapidVideOCR." in ctx


def test_live_postgres_bitemporal_supersede_and_tsvector_search() -> None:
    storage = MemoryStorage()
    test_uid = "test:pytest_ontology_rag"

    async def _roundtrip() -> None:
        await storage.ensure_rag_schema()
        id1 = await storage.add_triplet("Alex", "objetivo", "MVP v1", user_id=test_uid, source="test")
        id2 = await storage.add_triplet("Alex", "meta_atual", "TCC Final", user_id=test_uid, source="test")
        assert id1 > 0 and id2 > 0

        active = [
            r for r in await storage.get_all_triplets(user_id=test_uid, include_expired=False)
            if r.user_id == test_uid
        ]
        all_rows = [
            r for r in await storage.get_all_triplets(user_id=test_uid, include_expired=True)
            if r.user_id == test_uid
        ]
        assert len(active) == 1
        assert active[0].predicate == "meta_atual"
        assert active[0].object == "TCC Final"
        assert len(all_rows) == 2
        expired = [r for r in all_rows if r.valid_to is not None]
        assert len(expired) == 1 and expired[0].object == "MVP v1"

        lex_hits = [
            r for r in await storage.search_triplets_lexical("TCC Final", user_id=test_uid)
            if r.user_id == test_uid
        ]
        assert len(lex_hits) == 1 and lex_hits[0].object == "TCC Final"

    try:
        asyncio.run(_roundtrip())
    finally:
        with storage._get_connection() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM knowledge_triplets WHERE user_id = %s;", (test_uid,))
            conn.commit()


def test_workspace_snapshot_discoverable_and_client_is_modular() -> None:
    res = json.loads(search_tools("workspace", max_results=5))
    assert any("get_workspace_snapshot" in s for s in res["matches"])

    client_lines = len((ROOT / "core" / "client.py").read_text(encoding="utf-8").splitlines())
    prompt_lines = len((ROOT / "core" / "prompt_builder.py").read_text(encoding="utf-8").splitlines())
    parser_lines = len((ROOT / "core" / "tool_parser.py").read_text(encoding="utf-8").splitlines())
    assert client_lines < 450
    assert prompt_lines < 300
    assert parser_lines < 350


def test_identity_alias_predicates_and_or_tsquery_and_quiet_hours() -> None:
    from memory.idle_dreamer import IdleDreamer
    from memory.ontology import resolve_alias_terms

    assert canonicalize_predicate("apelido_de") == "eh_apelido_de"
    assert canonicalize_predicate("conhecido_como") == "eh_conhecido_como"
    assert canonicalize_predicate("chamar_de") == "prefere_ser_chamado_de"
    assert should_supersede("prefere_ser_chamado_de") is True
    assert should_supersede("eh_conhecido_como") is False

    triplets = [
        SimpleNamespace(subject="HandleX", predicate="eh_apelido_de", object="Alex", valid_to=None),
        SimpleNamespace(subject="OldNick", predicate="eh_apelido_de", object="OldName", valid_to="2026-01-01"),
    ]
    assert resolve_alias_terms(["handlex"], triplets) == ["Alex"]
    assert resolve_alias_terms(["oldnick"], triplets) == []

    or_q = MemoryStorage._build_or_tsquery("Qual o limite de VRAM na RX 7600?")
    assert "|" in or_q and "vram" in or_q and "7600" in or_q

    dreamer = IdleDreamer.__new__(IdleDreamer)
    dreamer.quiet_hours = "00:00-08:00"
    assert dreamer._is_in_quiet_hours(datetime(2026, 12, 30, 2, 10)) is True
    assert dreamer._is_in_quiet_hours(datetime(2026, 12, 30, 10, 0)) is False


def test_spreading_activation_propagates_with_threshold_and_degree_norm() -> None:
    from memory.graph_search import spread_activation

    now = datetime.now(timezone.utc)  # noqa: UP017
    t1 = SimpleNamespace(id=1, subject="Nick", predicate="eh_apelido_de", object="Alex", confidence=1.0, created_at=now, valid_to=None)
    t2 = SimpleNamespace(id=2, subject="Alex", predicate="desenvolve", object="ProjetoZ", confidence=1.0, created_at=now, valid_to=None)
    t3 = SimpleNamespace(id=3, subject="ProjetoZ", predicate="usa", object="Rust", confidence=1.0, created_at=now, valid_to=None)
    t_old = SimpleNamespace(id=4, subject="Alex", predicate="mora_em", object="Antiga", confidence=1.0, created_at=now, valid_to=now)

    ranked = spread_activation(
        [(1.0, t1)],
        [t1, t2, t3, t_old],
        recency_fn=lambda _: 1.0,
        damping=0.65,
        min_activation=0.14,
        limit=10,
    )
    ids = [t.id for _, t in ranked]
    assert 1 in ids and 2 in ids
    assert 4 not in ids  # aresta expirada (`valid_to` preenchido) nunca ativa
    assert ranked[0][1].id == 1
