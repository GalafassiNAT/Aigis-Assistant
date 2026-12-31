"""Recuperação híbrida (BM25/`tsvector` PT-BR + `pgvector` HNSW + RRF + decaimento temporal).

Roda 100% em CPU (`0%` VRAM) sobre o PostgreSQL local (`ai_assistant_postgres`),
mantendo compatibilidade com storages simulados em testes unitários.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from memory.graph_search import spread_activation
from memory.ontology import resolve_alias_terms

MEMORY_MISSES_LOG = Path("data/logs/memory_misses.jsonl")

_TRIVIAL_GREETING_WORDS: frozenset[str] = frozenset(
    {
        "oi",
        "olá",
        "ola",
        "eai",
        "eaí",
        "eae",
        "bom",
        "dia",
        "boa",
        "tarde",
        "noite",
        "tudo",
        "bem",
        "ok",
        "okay",
        "blz",
        "beleza",
        "valeu",
        "obrigado",
        "obrigada",
        "vlw",
        "show",
        "top",
        "certo",
        "combinado",
        "sim",
        "não",
        "nao",
        "tchau",
        "até",
        "ate",
        "hello",
        "hi",
    }
)

_PTBR_STOPWORDS: frozenset[str] = frozenset(
    {
        "para",
        "com",
        "sem",
        "por",
        "que",
        "qual",
        "quais",
        "quem",
        "onde",
        "quando",
        "como",
        "sobre",
        "meu",
        "minha",
        "meus",
        "minhas",
        "seu",
        "sua",
        "seus",
        "suas",
        "isso",
        "isto",
        "aquilo",
        "aqui",
        "ali",
        "esta",
        "este",
        "esse",
        "essa",
        "você",
        "voce",
        "aigis",
        "fala",
        "dizer",
        "saber",
    }
)


def is_trivial_greeting(text: str) -> bool:
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9_-]+", (text or "").lower())
    return not words or (len(words) <= 3 and all(w in _TRIVIAL_GREETING_WORDS for w in words))


def extract_query_tokens(text: str) -> list[str]:
    words = re.findall(r"[a-zA-ZÀ-ÿ0-9_-]+", (text or "").lower())
    return [w for w in words if len(w) >= 3 and w not in _PTBR_STOPWORDS]


def recency_factor(created_at: datetime | None, half_life_days: float = 45.0) -> float:
    """Decaimento exponencial suave (`1.0` agora -> `~0.5` em `half_life_days` dias)."""
    if created_at is None:
        return 0.75
    now = datetime.now(timezone.utc)  # noqa: UP017
    dt = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=timezone.utc)  # noqa: UP017
    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
    lam = math.log(2.0) / max(1.0, half_life_days)
    return 0.35 + 0.65 * math.exp(-lam * age_days)


def reciprocal_rank_fusion(
    *ranked_lists: list[Any],
    key_fn: Callable[[Any], str],
    k: int = 60,
    score_multiplier_fn: Callable[[Any], float] | None = None,
) -> list[tuple[float, Any]]:
    """Funde rankings heterogêneos (vetor + lexical) via RRF (`1 / (k + rank)`)."""
    scores: dict[str, float] = {}
    items_by_key: dict[str, Any] = {}
    for rlist in ranked_lists:
        for rank, item in enumerate(rlist, start=1):
            key = key_fn(item)
            if not key:
                continue
            scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in items_by_key:
                items_by_key[key] = item

    fused: list[tuple[float, Any]] = []
    for key, base_score in scores.items():
        item = items_by_key[key]
        mult = score_multiplier_fn(item) if score_multiplier_fn is not None else 1.0
        fused.append((base_score * mult, item))

    fused.sort(key=lambda pair: pair[0], reverse=True)
    return fused


def _format_source_tag(kind: str, obj: Any) -> str:
    """Formata proveniência em prosa natural (sem tags `[Memória: ...]` vazáveis)."""
    dt = getattr(obj, "created_at", None)
    date_s = dt.strftime("%Y-%m-%d") if isinstance(dt, datetime) else ""
    src = str(getattr(obj, "source", "") or "").strip()
    label = "fato" if kind == "grafo" else "lembrança"
    details: list[str] = []
    if date_s:
        details.append(f"{label} de {date_s}")
    if src:
        details.append(f"fonte: {src}")
    return f"({', '.join(details)})" if details else ""


def _triplet_line(t: Any) -> str:
    subj = "Usuário" if t.subject == "local:owner" else str(t.subject)
    pred = str(t.predicate).replace("_", " ")
    return f"{subj} {pred} {t.object}"


async def retrieve_hybrid_context(
    query: str,
    storage: Any,
    user_id: str,
    embedding_fn: Callable[[str], list[float]] | None = None,
    limit_memories: int = 4,
    limit_triplets: int = 8,
) -> str:
    """Executa busca híbrida (BM25/`tsvector` + `pgvector` HNSW + RRF + recency/confidence)."""
    clean_q = (query or "").strip()
    if is_trivial_greeting(clean_q):
        return ""

    query_tokens = extract_query_tokens(clean_q)
    linhas: list[str] = []
    vistos: set[str] = set()

    # 1. Memórias: fusão vetorial (pgvector) + lexical (tsvector OR) via RRF
    vector_mems: list[Any] = []
    lexical_mems: list[Any] = []
    query_vec: list[float] | None = None
    if embedding_fn is not None:
        try:
            query_vec = await asyncio.to_thread(embedding_fn, clean_q)
            vector_mems = await storage.search_memories(
                query_vec, limit=max(6, limit_memories * 2), min_similarity=0.28, user_id=user_id
            )
        except Exception as emb_err:  # noqa: BLE001
            logger.warning(f"[RAG] Busca vetorial indisponível, seguindo com lexical: {emb_err}")

    if hasattr(storage, "search_memories_lexical"):
        try:
            lexical_mems = await storage.search_memories_lexical(
                clean_q, limit=max(6, limit_memories * 2), user_id=user_id
            )
        except Exception as lex_err:  # noqa: BLE001
            logger.debug(f"[RAG] Busca lexical de memórias indisponível: {lex_err}")

    fused_mems = reciprocal_rank_fusion(
        vector_mems,
        lexical_mems,
        key_fn=lambda m: str(getattr(m, "content", "")),
        score_multiplier_fn=lambda m: recency_factor(getattr(m, "created_at", None)),
    )

    # 2. Grafo bi-temporal: sementes densas (pgvector) + lexicais (tsvector OR) -> Spreading Activation
    matched_triplets: list[Any] = []
    all_triplets_fallback: list[Any] = []
    expanded_q = clean_q
    try:
        all_triplets_fallback = await storage.get_all_triplets(user_id=user_id)
        aliases = resolve_alias_terms(query_tokens, all_triplets_fallback)
        if aliases:
            expanded_q = f"{clean_q} {' '.join(aliases)}"
    except Exception:  # noqa: BLE001
        pass

    lex_triplets: list[Any] = []
    vec_triplets: list[Any] = []
    if hasattr(storage, "search_triplets_lexical"):
        try:
            lex_triplets = await storage.search_triplets_lexical(
                expanded_q, limit=max(limit_triplets * 2, 12), user_id=user_id
            )
        except Exception as tr_err:  # noqa: BLE001
            logger.debug(f"[RAG] search_triplets_lexical indisponível, usando fallback: {tr_err}")

    if query_vec is not None and hasattr(storage, "search_triplets_vector"):
        try:
            vec_triplets = await storage.search_triplets_vector(
                query_vec, limit=max(limit_triplets, 8), min_similarity=0.28, user_id=user_id
            )
        except Exception as tv_err:  # noqa: BLE001
            logger.debug(f"[RAG] search_triplets_vector indisponível: {tv_err}")

    if lex_triplets or vec_triplets:
        fused_seeds = reciprocal_rank_fusion(
            vec_triplets,
            lex_triplets,
            key_fn=lambda t: f"{getattr(t, 'id', '')}:{_triplet_line(t)}",
            k=20,
            score_multiplier_fn=lambda t: (
                float(getattr(t, "confidence", 1.0) or 1.0)
                * recency_factor(getattr(t, "created_at", None))
            ),
        )
        max_seed = fused_seeds[0][0] if fused_seeds else 1.0
        norm_seeds = [(sc / max(max_seed, 1e-6), item) for sc, item in fused_seeds]
        if all_triplets_fallback:
            activated = spread_activation(
                norm_seeds,
                all_triplets_fallback,
                recency_fn=recency_factor,
                limit=limit_triplets,
            )
            matched_triplets = [t for _, t in activated]
        else:
            matched_triplets = [t for _, t in norm_seeds[:limit_triplets]]

    if not matched_triplets:
        if not all_triplets_fallback:
            all_triplets_fallback = await storage.get_all_triplets(user_id=user_id)
        expanded_tokens = extract_query_tokens(expanded_q)
        scored: list[tuple[float, Any]] = []
        for t in all_triplets_fallback:
            if getattr(t, "valid_to", None) is not None:
                continue
            fato_lower = _triplet_line(t).lower()
            overlap = sum(1 for tok in expanded_tokens if tok in fato_lower)
            if overlap > 0:
                conf = float(getattr(t, "confidence", 1.0) or 1.0)
                scored.append((overlap * conf * recency_factor(getattr(t, "created_at", None)), t))
        scored.sort(key=lambda item: item[0], reverse=True)
        matched_triplets = [t for _, t in scored[:limit_triplets]]

    for t in matched_triplets[:limit_triplets]:
        fato = _triplet_line(t)
        if fato not in vistos:
            vistos.add(fato)
            tag = _format_source_tag("grafo", t)
            linhas.append(f"- {tag} {fato}" if tag else f"- {fato}")

    # Para perguntas reflexivas curtas sem match lexical direto, traz até 5 fatos ativos recentes
    if len(linhas) < 3 and any(
        m in clean_q.lower()
        for m in ("quem", "qual", "lembra", "você sabe", "voce sabe", "meu", "minha", "sobre mim")
    ):
        extras = all_triplets_fallback or await storage.get_all_triplets(user_id=user_id)
        active_extras = [t for t in extras if getattr(t, "valid_to", None) is None]
        active_extras.sort(
            key=lambda t: (
                float(getattr(t, "confidence", 1.0) or 1.0),
                getattr(t, "created_at", None) or datetime.min.replace(tzinfo=timezone.utc),  # noqa: UP017
            ),
            reverse=True,
        )
        for t in active_extras[:5]:
            fato = _triplet_line(t)
            if fato not in vistos:
                vistos.add(fato)
                tag = _format_source_tag("grafo", t)
            linhas.append(f"- {tag} {fato}" if tag else f"- {fato}")

    for _, m in fused_mems[:limit_memories]:
        content = str(getattr(m, "content", ""))
        if content and content not in vistos:
            vistos.add(content)
            tag = _format_source_tag("episódica", m)
            linhas.append(f"- {tag} {content}" if tag else f"- {content}")

    if linhas:
        return "\n\n# Contexto Relevante da Memória Permanente:\n" + "\n".join(linhas)

    try:
        MEMORY_MISSES_LOG.parent.mkdir(parents=True, exist_ok=True)
        with MEMORY_MISSES_LOG.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
                        "query": clean_q[:200],
                        "tokens": query_tokens[:12],
                        "user_id": user_id,
                        "hit_count": 0,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    except OSError:
        pass
    return ""
