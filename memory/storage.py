import asyncio
import json
import os
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_DB_URL = os.getenv(
    "DATABASE_URL", "postgresql://ai_user:ai_password@localhost:5433/ai_assistant"
)


# --- MODELOS DE DADOS (DOMÍNIO) ---


class MemoryRecord(BaseModel):
    """Representa um fragmento de memória semântica recuperado do banco."""

    id: int
    user_id: str = "local:owner"
    content: str
    similarity: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None


class KnowledgeTriplet(BaseModel):
    """Representa uma relação atômica bi-temporal no Grafo de Conhecimento."""

    id: int
    user_id: str = "local:owner"
    subject: str
    predicate: str
    object: str
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    confidence: float = 1.0
    source: str = "dialogue"
    raw_predicate: str = ""
    created_at: datetime | None = None


class UserProfileTrait(BaseModel):
    """Representa um traço de perfil, hábito ou estilo do usuário ou contato."""

    id: int
    user_id: str = "local:owner"
    category: str
    attribute: str
    description: str
    confidence: float = 1.0
    created_at: datetime | None = None
    updated_at: datetime | None = None


class EpisodicMemory(BaseModel):
    """Representa uma memória autobiográfica datada de eventos ou sessões compartilhadas."""

    id: int
    user_id: str = "local:owner"
    title: str
    summary: str
    emotional_tone: str | None = "neutro"
    key_topics: list[str] = Field(default_factory=list)
    occurred_on: str | None = None
    created_at: datetime | None = None


class ActivitySession(BaseModel):
    """Representa um bloco consolidado de atividade no desktop ou mobile."""

    id: int
    user_id: str = "local:owner"
    app_class: str
    window_title: str = ""
    category: str = "geral"
    project: str = ""
    source: str = "desktop"
    started_at: datetime
    ended_at: datetime
    duration_seconds: int
    is_productive: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskLedgerItem(BaseModel):
    """Representa uma tarefa ou marco no livro-razão temporal da Aigis."""

    id: int
    user_id: str = "local:owner"
    title: str
    status: str = "todo"
    category: str = "geral"
    project: str = ""
    due_at: datetime | None = None
    source: str = "aigis"
    notes: str = ""
    created_at: datetime | None = None
    updated_at: datetime | None = None
    completed_at: datetime | None = None


# --- REPOSITÓRIO DE MEMÓRIA (MULTI-USER) ---


def normalize_storage_user_id(user_id: str | None) -> str:
    """Normaliza apenas IDs locais (`local:<user>`) para `local:owner`.

    IDs externos (ex.: `discord:<id>`) permanecem estritamente isolados para impedir
    que convidados leiam ou gravem dados do dono em ambientes multi-usuário.
    """
    uid = (user_id or "").strip()
    if not uid or uid.startswith("local:"):
        return "local:owner"
    return uid


class MemoryStorage:
    def __init__(self, db_url: str = DEFAULT_DB_URL):
        self.db_url = db_url
        self._temporal_tables_ready = False
        self._rag_schema_ready = False

    def _sync_ensure_rag_schema(self) -> None:
        if self._rag_schema_ready:
            return
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                ALTER TABLE knowledge_triplets
                    ADD COLUMN IF NOT EXISTS valid_from TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    ADD COLUMN IF NOT EXISTS valid_to TIMESTAMP WITH TIME ZONE NULL,
                    ADD COLUMN IF NOT EXISTS confidence FLOAT DEFAULT 1.0,
                    ADD COLUMN IF NOT EXISTS source VARCHAR(40) DEFAULT 'dialogue',
                    ADD COLUMN IF NOT EXISTS raw_predicate VARCHAR(255) DEFAULT '',
                    ADD COLUMN IF NOT EXISTS embedding vector(384);
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_triplets_active ON knowledge_triplets(user_id, valid_to);"
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_triplets_embedding_hnsw ON knowledge_triplets
                USING hnsw (embedding vector_cosine_ops);
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_tsv ON memories
                USING gin (to_tsvector('portuguese', content));
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_triplets_tsv ON knowledge_triplets
                USING gin (to_tsvector('portuguese', subject || ' ' || predicate || ' ' || object));
                """
            )
            conn.commit()
        self._rag_schema_ready = True

    async def ensure_rag_schema(self) -> None:
        """Aplica migração idempotente bi-temporal e índices GIN `tsvector` PT-BR."""
        await asyncio.to_thread(self._sync_ensure_rag_schema)

    def _get_connection(self):
        conn = psycopg.connect(self.db_url, connect_timeout=2)
        register_vector(conn)
        return conn

    # --- MEMÓRIAS VETORIAIS (SEMÂNTICAS) ---

    def _sync_add_memory(
        self,
        content: str,
        embedding: list[float] | np.ndarray | None,
        metadata: dict | None,
        user_id: str,
    ) -> int:
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        vec = np.array(embedding, dtype=np.float32) if embedding is not None else None

        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories (content, metadata, embedding, user_id)
                VALUES (%s, %s, %s, %s)
                RETURNING id;
                """,
                (content, metadata_json, vec, user_id),
            )
            mem_id = cur.fetchone()[0]
            conn.commit()
            return mem_id

    async def add_memory(
        self,
        content: str,
        embedding: list[float] | np.ndarray | None = None,
        metadata: dict | None = None,
        user_id: str = "local:owner",
    ) -> int:
        """Salva um texto e seu embedding vetorial atrelados a um usuário."""
        return await asyncio.to_thread(self._sync_add_memory, content, embedding, metadata, user_id)

    def _sync_search_memories(
        self,
        query_embedding: list[float] | np.ndarray,
        limit: int = 5,
        min_similarity: float = 0.25,
        user_id: str = "local:owner",
    ) -> list[MemoryRecord]:
        user_id = normalize_storage_user_id(user_id)
        vec = np.array(query_embedding, dtype=np.float32)
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, metadata, 1 - (embedding <=> %s) AS similarity, created_at, user_id
                FROM memories
                WHERE user_id = %s
                  AND embedding IS NOT NULL
                  AND (1 - (embedding <=> %s)) >= %s
                ORDER BY embedding <=> %s
                LIMIT %s;
                """,
                (vec, user_id, vec, min_similarity, vec, limit),
            )
            rows = cur.fetchall()
            results = []
            for row in rows:
                meta = row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}")
                results.append(
                    MemoryRecord(
                        id=row[0],
                        content=row[1],
                        metadata=meta,
                        similarity=round(float(row[3]), 4),
                        created_at=row[4],
                        user_id=row[5] or user_id,
                    )
                )
            return results

    async def search_memories(
        self,
        query_embedding: list[float] | np.ndarray,
        limit: int = 5,
        min_similarity: float = 0.25,
        user_id: str = "local:owner",
    ) -> list[MemoryRecord]:
        """Busca as memórias do usuário mais próximas semanticamente usando distância de cosseno (<=>)."""
        return await asyncio.to_thread(
            self._sync_search_memories, query_embedding, limit, min_similarity, user_id
        )

    @staticmethod
    def _build_or_tsquery(query: str) -> str:
        """Constrói expressão `to_tsquery` OR (`tok1 | tok2`) evitando zeros de `AND` estrito."""
        import re

        stopwords = {
            "para", "com", "sem", "por", "que", "qual", "quais", "quem", "onde",
            "quando", "como", "sobre", "meu", "minha", "meus", "minhas", "seu",
            "sua", "isso", "isto", "aquilo", "aqui", "voce", "você", "nao", "não",
            "aigis", "seria", "tente", "encontrar", "memoria", "memória", "disse",
        }
        tokens = [
            t for t in re.findall(r"[a-zA-ZÀ-ÿ0-9]+", (query or "").lower())
            if len(t) >= 3 and t not in stopwords
        ]
        # Mantém únicos preservando ordem (máx. 12 termos para evitar query gigante)
        uniq = list(dict.fromkeys(tokens))[:12]
        return " | ".join(uniq)

    def _sync_search_memories_lexical(
        self,
        query: str,
        limit: int = 6,
        user_id: str = "local:owner",
    ) -> list[MemoryRecord]:
        user_id = normalize_storage_user_id(user_id)
        self._sync_ensure_rag_schema()
        or_q = self._build_or_tsquery(query)
        if not or_q:
            return []
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, content, metadata,
                       ts_rank_cd(to_tsvector('portuguese', content), to_tsquery('portuguese', %s)) AS rank,
                       created_at, user_id
                FROM memories
                WHERE user_id = %s
                  AND to_tsvector('portuguese', content) @@ to_tsquery('portuguese', %s)
                ORDER BY rank DESC, created_at DESC
                LIMIT %s;
                """,
                (or_q, user_id, or_q, limit),
            )
            rows = cur.fetchall()
            results = []
            for row in rows:
                meta = row[2] if isinstance(row[2], dict) else json.loads(row[2] or "{}")
                results.append(
                    MemoryRecord(
                        id=row[0],
                        content=row[1],
                        metadata=meta,
                        similarity=float(row[3]) if row[3] is not None else 0.0,
                        created_at=row[4],
                        user_id=row[5] or user_id,
                    )
                )
            return results

    async def search_memories_lexical(
        self,
        query: str,
        limit: int = 6,
        user_id: str = "local:owner",
    ) -> list[MemoryRecord]:
        """Busca lexical BM25/`tsvector` em português nas memórias persistentes."""
        return await asyncio.to_thread(self._sync_search_memories_lexical, query, limit, user_id)

    # --- GRAFO DE CONHECIMENTO (TRIPLETOS) ---

    def _sync_add_triplet(
        self,
        subject: str,
        predicate: str,
        object_: str,
        user_id: str,
        confidence: float = 1.0,
        source: str = "dialogue",
        supersede: bool = True,
        embedding: list[float] | None = None,
    ) -> int:
        from memory.ontology import normalize_triplet, should_supersede

        self._sync_ensure_rag_schema()
        subj, canon_pred, obj, raw_pred = normalize_triplet(subject, predicate, object_)
        emb_val = np.array(embedding, dtype=np.float32) if embedding is not None else None
        with self._get_connection() as conn, conn.cursor() as cur:
            if supersede and should_supersede(canon_pred):
                cur.execute(
                    """
                    UPDATE knowledge_triplets
                    SET valid_to = CURRENT_TIMESTAMP
                    WHERE user_id = %s
                      AND LOWER(subject) = LOWER(%s)
                      AND predicate = %s
                      AND LOWER(object) <> LOWER(%s)
                      AND valid_to IS NULL;
                    """,
                    (user_id, subj, canon_pred, obj),
                )
            cur.execute(
                """
                INSERT INTO knowledge_triplets
                    (subject, predicate, object, user_id, confidence, source, raw_predicate, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (subj, canon_pred, obj, user_id, float(confidence), source, raw_pred, emb_val),
            )
            triplet_id = cur.fetchone()[0]
            conn.commit()
            return triplet_id

    async def add_triplet(
        self,
        subject: str,
        predicate: str,
        object_: str,
        user_id: str = "local:owner",
        confidence: float = 1.0,
        source: str = "dialogue",
        supersede: bool = True,
        embedding: list[float] | None = None,
    ) -> int:
        """Adiciona fato bi-temporal normalizado pela micro-ontologia (com vetor opcional)."""
        return await asyncio.to_thread(
            self._sync_add_triplet,
            subject,
            predicate,
            object_,
            user_id,
            confidence,
            source,
            supersede,
            embedding,
        )

    def _sync_add_triplets(self, triplets: list[dict], user_id: str) -> list[int]:
        """Grava múltiplos fatos normalizados em uma única transação atômica."""
        from memory.ontology import normalize_triplet, should_supersede

        self._sync_ensure_rag_schema()
        ids = []
        with self._get_connection() as conn, conn.cursor() as cur:
            for t in triplets:
                subj, canon_pred, obj, raw_pred = normalize_triplet(
                    t["subject"], t["predicate"], t["object"]
                )
                if should_supersede(canon_pred):
                    cur.execute(
                        """
                        UPDATE knowledge_triplets
                        SET valid_to = CURRENT_TIMESTAMP
                        WHERE user_id = %s
                          AND LOWER(subject) = LOWER(%s)
                          AND predicate = %s
                          AND LOWER(object) <> LOWER(%s)
                          AND valid_to IS NULL;
                        """,
                        (user_id, subj, canon_pred, obj),
                    )
                cur.execute(
                    """
                    INSERT INTO knowledge_triplets
                        (subject, predicate, object, user_id, confidence, source, raw_predicate)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    RETURNING id;
                    """,
                    (
                        subj,
                        canon_pred,
                        obj,
                        user_id,
                        float(t.get("confidence", 1.0)),
                        str(t.get("source", "dialogue")),
                        raw_pred,
                    ),
                )
                ids.append(cur.fetchone()[0])
            conn.commit()
        return ids

    async def add_triplets(self, triplets: list[dict], user_id: str = "local:owner") -> list[int]:
        """Adiciona uma lista de fatos estruturados de uma só vez."""
        return await asyncio.to_thread(self._sync_add_triplets, triplets, user_id)

    def _sync_search_triplets_lexical(
        self,
        query: str,
        limit: int = 8,
        user_id: str = "local:owner",
        include_expired: bool = False,
    ) -> list[KnowledgeTriplet]:
        user_id = normalize_storage_user_id(user_id)
        self._sync_ensure_rag_schema()
        or_q = self._build_or_tsquery(query)
        if not or_q:
            return []
        active_clause = "" if include_expired else "AND valid_to IS NULL"
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, subject, predicate, object, created_at, user_id,
                       valid_from, valid_to, confidence, source, raw_predicate
                FROM knowledge_triplets
                WHERE user_id = %s
                  {active_clause}
                  AND to_tsvector('portuguese', subject || ' ' || predicate || ' ' || object)
                      @@ to_tsquery('portuguese', %s)
                ORDER BY ts_rank_cd(
                    to_tsvector('portuguese', subject || ' ' || predicate || ' ' || object),
                    to_tsquery('portuguese', %s)
                ) DESC, confidence DESC, created_at DESC
                LIMIT %s;
                """,
                (user_id, or_q, or_q, limit),
            )
            rows = cur.fetchall()
            return [
                KnowledgeTriplet(
                    id=r[0],
                    subject=r[1],
                    predicate=r[2],
                    object=r[3],
                    created_at=r[4],
                    user_id=r[5] or user_id,
                    valid_from=r[6],
                    valid_to=r[7],
                    confidence=float(r[8] if r[8] is not None else 1.0),
                    source=r[9] or "dialogue",
                    raw_predicate=r[10] or "",
                )
                for r in rows
            ]

    def _sync_search_triplets_vector(
        self,
        query_embedding: list[float] | np.ndarray,
        limit: int = 10,
        min_similarity: float = 0.25,
        user_id: str = "local:owner",
    ) -> list[KnowledgeTriplet]:
        user_id = normalize_storage_user_id(user_id)
        self._sync_ensure_rag_schema()
        vec = np.array(query_embedding, dtype=np.float32)
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, subject, predicate, object, created_at, user_id,
                       valid_from, valid_to, confidence, source, raw_predicate,
                       1 - (embedding <=> %s) AS sim
                FROM knowledge_triplets
                WHERE user_id = %s
                  AND valid_to IS NULL
                  AND embedding IS NOT NULL
                  AND 1 - (embedding <=> %s) >= %s
                ORDER BY embedding <=> %s
                LIMIT %s;
                """,
                (vec, user_id, vec, min_similarity, vec, limit),
            )
            return [
                KnowledgeTriplet(
                    id=r[0],
                    subject=r[1],
                    predicate=r[2],
                    object=r[3],
                    created_at=r[4],
                    user_id=r[5] or user_id,
                    valid_from=r[6],
                    valid_to=r[7],
                    confidence=float(r[8] if r[8] is not None else 1.0),
                    source=r[9] or "dialogue",
                    raw_predicate=r[10] or "",
                )
                for r in cur.fetchall()
            ]

    async def search_triplets_vector(
        self,
        query_embedding: list[float] | np.ndarray,
        limit: int = 10,
        min_similarity: float = 0.25,
        user_id: str = "local:owner",
    ) -> list[KnowledgeTriplet]:
        """Busca semântica direta (`pgvector` HNSW) sobre fatos ativos do grafo."""
        return await asyncio.to_thread(
            self._sync_search_triplets_vector, query_embedding, limit, min_similarity, user_id
        )

    async def search_triplets_lexical(
        self,
        query: str,
        limit: int = 8,
        user_id: str = "local:owner",
        include_expired: bool = False,
    ) -> list[KnowledgeTriplet]:
        """Busca lexical indexada (`tsvector` PT-BR) apenas em fatos ativos do grafo."""
        return await asyncio.to_thread(
            self._sync_search_triplets_lexical, query, limit, user_id, include_expired
        )

    def _sync_get_all_triplets(
        self, user_id: str, include_expired: bool = False
    ) -> list[KnowledgeTriplet]:
        user_id = normalize_storage_user_id(user_id)
        self._sync_ensure_rag_schema()
        active_clause = "" if include_expired else "AND valid_to IS NULL"
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, subject, predicate, object, created_at, user_id,
                       valid_from, valid_to, confidence, source, raw_predicate
                FROM knowledge_triplets
                WHERE user_id = %s
                  {active_clause}
                ORDER BY id ASC;
                """,
                (user_id,),
            )
            rows = cur.fetchall()
            return [
                KnowledgeTriplet(
                    id=r[0],
                    subject=r[1],
                    predicate=r[2],
                    object=r[3],
                    created_at=r[4],
                    user_id=r[5] or user_id,
                    valid_from=r[6],
                    valid_to=r[7],
                    confidence=float(r[8] if r[8] is not None else 1.0),
                    source=r[9] or "dialogue",
                    raw_predicate=r[10] or "",
                )
                for r in rows
            ]

    async def get_all_triplets(
        self, user_id: str = "local:owner", include_expired: bool = False
    ) -> list[KnowledgeTriplet]:
        """Retorna fatos do grafo (por padrão apenas ativos, `valid_to IS NULL`)."""
        return await asyncio.to_thread(self._sync_get_all_triplets, user_id, include_expired)

    # --- PERFIL DO USUÁRIO & DINÂMICA SOCIAL ---

    def _sync_upsert_user_profile(
        self,
        category: str,
        attribute: str,
        description: str,
        confidence: float,
        user_id: str,
    ) -> int:
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_profiles (user_id, category, attribute, description, confidence, updated_at)
                VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (user_id, category, attribute)
                DO UPDATE SET
                    description = EXCLUDED.description,
                    confidence = EXCLUDED.confidence,
                    updated_at = CURRENT_TIMESTAMP
                RETURNING id;
                """,
                (user_id, category.strip().lower(), attribute.strip().lower(), description.strip(), confidence),
            )
            trait_id = cur.fetchone()[0]
            conn.commit()
            return trait_id

    async def upsert_user_profile(
        self,
        category: str,
        attribute: str,
        description: str,
        confidence: float = 1.0,
        user_id: str = "local:owner",
    ) -> int:
        """Grava ou atualiza um traço comportamental, hábito ou estilo do usuário/contato."""
        return await asyncio.to_thread(
            self._sync_upsert_user_profile, category, attribute, description, confidence, user_id
        )

    def _sync_get_user_profile(self, user_id: str, category: str | None = None) -> list[UserProfileTrait]:
        user_id = normalize_storage_user_id(user_id)
        with self._get_connection() as conn, conn.cursor() as cur:
            if category:
                cur.execute(
                    """
                    SELECT id, user_id, category, attribute, description, confidence, created_at, updated_at
                    FROM user_profiles
                    WHERE user_id = %s AND category = %s
                    ORDER BY confidence DESC, updated_at DESC;
                    """,
                    (user_id, category.strip().lower()),
                )
            else:
                cur.execute(
                    """
                    SELECT id, user_id, category, attribute, description, confidence, created_at, updated_at
                    FROM user_profiles
                    WHERE user_id = %s
                    ORDER BY category ASC, confidence DESC, updated_at DESC;
                    """,
                    (user_id,),
                )
            rows = cur.fetchall()
            return [
                UserProfileTrait(
                    id=r[0],
                    user_id=r[1],
                    category=r[2],
                    attribute=r[3],
                    description=r[4],
                    confidence=float(r[5]),
                    created_at=r[6],
                    updated_at=r[7],
                )
                for r in rows
            ]

    async def get_user_profile(
        self, user_id: str = "local:owner", category: str | None = None
    ) -> list[UserProfileTrait]:
        """Recupera o perfil estruturado (hábitos, preferências, estilo) do usuário."""
        return await asyncio.to_thread(self._sync_get_user_profile, user_id, category)

    # --- MEMÓRIAS EPISÓDICAS & LINHA DO TEMPO AUTOBIOGRÁFICA ---

    def _sync_add_episodic_memory(
        self,
        title: str,
        summary: str,
        emotional_tone: str,
        key_topics: list[str],
        user_id: str,
    ) -> int:
        topics_json = json.dumps(key_topics or [], ensure_ascii=False)
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO episodic_memories (user_id, title, summary, emotional_tone, key_topics, occurred_on)
                VALUES (%s, %s, %s, %s, %s, CURRENT_DATE)
                RETURNING id;
                """,
                (user_id, title.strip(), summary.strip(), emotional_tone.strip(), topics_json),
            )
            ep_id = cur.fetchone()[0]
            conn.commit()
            return ep_id

    async def add_episodic_memory(
        self,
        title: str,
        summary: str,
        emotional_tone: str = "neutro",
        key_topics: list[str] | None = None,
        user_id: str = "local:owner",
    ) -> int:
        """Salva uma memória episódica autobiográfica (resumo de uma sessão ou dia)."""
        return await asyncio.to_thread(
            self._sync_add_episodic_memory, title, summary, emotional_tone, key_topics or [], user_id
        )

    def _sync_get_recent_episodes(self, limit: int, user_id: str) -> list[EpisodicMemory]:
        user_id = normalize_storage_user_id(user_id)
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, user_id, title, summary, emotional_tone, key_topics, occurred_on, created_at
                FROM episodic_memories
                WHERE user_id = %s
                ORDER BY occurred_on DESC, id DESC
                LIMIT %s;
                """,
                (user_id, limit),
            )
            rows = cur.fetchall()
            return [
                EpisodicMemory(
                    id=r[0],
                    user_id=r[1],
                    title=r[2],
                    summary=r[3],
                    emotional_tone=r[4],
                    key_topics=r[5] if isinstance(r[5], list) else json.loads(r[5] or "[]"),
                    occurred_on=str(r[6]),
                    created_at=r[7],
                )
                for r in rows
            ]

    async def get_recent_episodes(
        self, limit: int = 5, user_id: str = "local:owner"
    ) -> list[EpisodicMemory]:
        """Recupera os episódios recentes da história compartilhada com o usuário."""
        return await asyncio.to_thread(self._sync_get_recent_episodes, limit, user_id)

    # --- ESTADO TEMPORAL: SESSÕES DE ATIVIDADE & TASK LEDGER ---

    def _sync_ensure_temporal_tables(self) -> None:
        if self._temporal_tables_ready:
            return
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS activity_sessions (
                    id SERIAL PRIMARY KEY,
                    user_id VARCHAR(100) NOT NULL DEFAULT 'local:owner',
                    app_class VARCHAR(120) NOT NULL,
                    window_title TEXT DEFAULT '',
                    category VARCHAR(50) NOT NULL DEFAULT 'geral',
                    project VARCHAR(120) DEFAULT '',
                    source VARCHAR(30) DEFAULT 'desktop',
                    started_at TIMESTAMP WITH TIME ZONE NOT NULL,
                    ended_at TIMESTAMP WITH TIME ZONE NOT NULL,
                    duration_seconds INT NOT NULL,
                    is_productive BOOLEAN DEFAULT TRUE,
                    metadata JSONB DEFAULT '{}'::jsonb
                );
                CREATE INDEX IF NOT EXISTS idx_activity_sessions_time
                    ON activity_sessions(user_id, started_at DESC);

                CREATE TABLE IF NOT EXISTS task_ledger (
                    id SERIAL PRIMARY KEY,
                    user_id VARCHAR(100) NOT NULL DEFAULT 'local:owner',
                    title VARCHAR(255) NOT NULL,
                    status VARCHAR(30) NOT NULL DEFAULT 'todo',
                    category VARCHAR(50) DEFAULT 'geral',
                    project VARCHAR(120) DEFAULT '',
                    due_at TIMESTAMP WITH TIME ZONE NULL,
                    source VARCHAR(50) DEFAULT 'aigis',
                    notes TEXT DEFAULT '',
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP WITH TIME ZONE NULL
                );
                CREATE INDEX IF NOT EXISTS idx_task_ledger_status
                    ON task_ledger(user_id, status, updated_at DESC);
                """
            )
            conn.commit()
        self._temporal_tables_ready = True

    async def ensure_temporal_tables(self) -> None:
        """Garante idempotentemente que `activity_sessions` e `task_ledger` existem no banco."""
        await asyncio.to_thread(self._sync_ensure_temporal_tables)

    def _sync_add_activity_session(
        self,
        app_class: str,
        window_title: str,
        category: str,
        project: str,
        started_at: datetime,
        ended_at: datetime,
        duration_seconds: int,
        is_productive: bool,
        source: str,
        metadata: dict[str, Any] | None,
        user_id: str,
    ) -> int:
        self._sync_ensure_temporal_tables()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO activity_sessions (
                    user_id, app_class, window_title, category, project, source,
                    started_at, ended_at, duration_seconds, is_productive, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    user_id,
                    (app_class or "desktop")[:120],
                    window_title or "",
                    (category or "geral")[:50],
                    (project or "")[:120],
                    (source or "desktop")[:30],
                    started_at,
                    ended_at,
                    int(max(0, duration_seconds)),
                    bool(is_productive),
                    meta_json,
                ),
            )
            row_id = cur.fetchone()[0]
            conn.commit()
            return row_id

    async def add_activity_session(
        self,
        app_class: str,
        window_title: str,
        category: str,
        project: str,
        started_at: datetime,
        ended_at: datetime,
        duration_seconds: int,
        is_productive: bool = True,
        source: str = "desktop",
        metadata: dict[str, Any] | None = None,
        user_id: str = "local:owner",
    ) -> int:
        """Persiste uma sessão concluída de foco/atividade no PostgreSQL."""
        return await asyncio.to_thread(
            self._sync_add_activity_session,
            app_class,
            window_title,
            category,
            project,
            started_at,
            ended_at,
            duration_seconds,
            is_productive,
            source,
            metadata,
            user_id,
        )

    def _sync_get_activity_summary(self, days: int, user_id: str) -> dict[str, Any]:
        self._sync_ensure_temporal_tables()
        window_days = max(1, int(days))
        cutoff = datetime.now().astimezone().replace(
            hour=0, minute=0, second=0, microsecond=0
        ) - timedelta(days=window_days - 1)

        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT app_class, window_title, category, project, source,
                       started_at, ended_at, duration_seconds, is_productive
                FROM activity_sessions
                WHERE user_id = %s AND started_at >= %s
                ORDER BY ended_at DESC, id DESC;
                """,
                (user_id, cutoff),
            )
            rows = cur.fetchall()

        by_category: dict[str, int] = {}
        by_project: dict[str, int] = {}
        productive_seconds = 0
        leisure_seconds = 0
        total_seconds = 0
        recent_sessions: list[dict[str, Any]] = []

        for r in rows:
            app_cls, title, cat, proj, src, started_at, ended_at, dur, is_prod = r
            dur_int = int(dur or 0)
            total_seconds += dur_int
            by_category[cat] = by_category.get(cat, 0) + dur_int
            if proj:
                by_project[proj] = by_project.get(proj, 0) + dur_int
            if is_prod:
                productive_seconds += dur_int
            elif cat == "lazer":
                leisure_seconds += dur_int

            if len(recent_sessions) < 5:
                recent_sessions.append(
                    {
                        "app_class": app_cls,
                        "window_title": title,
                        "category": cat,
                        "project": proj,
                        "source": src,
                        "started_at": started_at.isoformat() if started_at else "",
                        "ended_at": ended_at.isoformat() if ended_at else "",
                        "duration_seconds": dur_int,
                        "is_productive": bool(is_prod),
                    }
                )

        by_category_sorted = dict(sorted(by_category.items(), key=lambda kv: kv[1], reverse=True))
        by_project_sorted = dict(sorted(by_project.items(), key=lambda kv: kv[1], reverse=True))
        return {
            "days": window_days,
            "total_seconds": total_seconds,
            "productive_seconds": productive_seconds,
            "leisure_seconds": leisure_seconds,
            "by_category": by_category_sorted,
            "by_project": by_project_sorted,
            "session_count": len(rows),
            "recent_sessions": recent_sessions,
        }

    async def get_activity_summary(
        self, days: int = 1, user_id: str = "local:owner"
    ) -> dict[str, Any]:
        """Agrega sessões de atividade por categoria e projeto dentro da janela especificada."""
        return await asyncio.to_thread(self._sync_get_activity_summary, days, user_id)

    def _sync_add_or_update_task(
        self,
        title: str,
        status: str,
        category: str,
        project: str,
        due_at: datetime | None,
        source: str,
        notes: str,
        user_id: str,
    ) -> int:
        self._sync_ensure_temporal_tables()
        clean_title = (title or "").strip()[:255]
        clean_status = (status or "todo").strip().lower()
        if clean_status not in ("todo", "in_progress", "done", "deferred"):
            clean_status = "todo"

        with self._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id FROM task_ledger
                WHERE user_id = %s AND status != 'done' AND title ILIKE %s
                ORDER BY updated_at DESC LIMIT 1;
                """,
                (user_id, clean_title),
            )
            existing = cur.fetchone()
            if existing:
                task_id = existing[0]
                cur.execute(
                    """
                    UPDATE task_ledger
                    SET status = %s,
                        category = %s,
                        project = %s,
                        due_at = COALESCE(%s, due_at),
                        notes = CASE WHEN %s != '' THEN %s ELSE notes END,
                        updated_at = CURRENT_TIMESTAMP,
                        completed_at = CASE
                            WHEN %s = 'done' THEN COALESCE(completed_at, CURRENT_TIMESTAMP)
                            ELSE NULL
                        END
                    WHERE id = %s;
                    """,
                    (
                        clean_status,
                        (category or "geral")[:50],
                        (project or "")[:120],
                        due_at,
                        notes or "",
                        notes or "",
                        clean_status,
                        task_id,
                    ),
                )
                conn.commit()
                return task_id

            cur.execute(
                """
                INSERT INTO task_ledger (
                    user_id, title, status, category, project, due_at, source, notes, completed_at
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s, %s,
                    CASE WHEN %s = 'done' THEN CURRENT_TIMESTAMP ELSE NULL END
                )
                RETURNING id;
                """,
                (
                    user_id,
                    clean_title,
                    clean_status,
                    (category or "geral")[:50],
                    (project or "")[:120],
                    due_at,
                    (source or "aigis")[:50],
                    notes or "",
                    clean_status,
                ),
            )
            new_id = cur.fetchone()[0]
            conn.commit()
            return new_id

    async def add_or_update_task(
        self,
        title: str,
        status: str = "todo",
        category: str = "geral",
        project: str = "",
        due_at: datetime | None = None,
        source: str = "aigis",
        notes: str = "",
        user_id: str = "local:owner",
    ) -> int:
        """Cria ou atualiza uma tarefa acordada no `task_ledger`."""
        return await asyncio.to_thread(
            self._sync_add_or_update_task,
            title,
            status,
            category,
            project,
            due_at,
            source,
            notes,
            user_id,
        )

    def _sync_update_task_status(
        self,
        task_id: int | None,
        title_query: str | None,
        status: str,
        notes: str | None,
        user_id: str,
    ) -> dict[str, Any]:
        self._sync_ensure_temporal_tables()
        clean_status = (status or "done").strip().lower()
        if clean_status not in ("todo", "in_progress", "done", "deferred"):
            return {"success": False, "error": f"Status inválido: {status}"}

        with self._get_connection() as conn, conn.cursor() as cur:
            row = None
            if task_id:
                cur.execute(
                    "SELECT id, title FROM task_ledger WHERE id = %s AND user_id = %s;",
                    (int(task_id), user_id),
                )
                row = cur.fetchone()
            elif title_query and title_query.strip():
                cur.execute(
                    """
                    SELECT id, title FROM task_ledger
                    WHERE user_id = %s AND title ILIKE %s
                    ORDER BY (status = 'done') ASC, updated_at DESC LIMIT 1;
                    """,
                    (user_id, f"%{title_query.strip()}%"),
                )
                row = cur.fetchone()

            if not row:
                return {
                    "success": False,
                    "error": f"Tarefa não localizada (id={task_id}, query='{title_query or ''}').",
                }

            target_id, target_title = row
            cur.execute(
                """
                UPDATE task_ledger
                SET status = %s,
                    notes = COALESCE(%s, notes),
                    updated_at = CURRENT_TIMESTAMP,
                    completed_at = CASE
                        WHEN %s = 'done' THEN COALESCE(completed_at, CURRENT_TIMESTAMP)
                        ELSE NULL
                    END
                WHERE id = %s;
                """,
                (clean_status, notes, clean_status, target_id),
            )
            conn.commit()
            return {"success": True, "id": target_id, "title": target_title, "status": clean_status}

    async def update_task_status(
        self,
        task_id: int | None = None,
        title_query: str | None = None,
        status: str = "done",
        notes: str | None = None,
        user_id: str = "local:owner",
    ) -> dict[str, Any]:
        """Atualiza o status de uma tarefa por ID ou trecho do título."""
        return await asyncio.to_thread(
            self._sync_update_task_status, task_id, title_query, status, notes, user_id
        )

    def _sync_list_tasks(
        self, status: str | None, limit: int, user_id: str
    ) -> list[TaskLedgerItem]:
        self._sync_ensure_temporal_tables()
        with self._get_connection() as conn, conn.cursor() as cur:
            if status:
                cur.execute(
                    """
                    SELECT id, user_id, title, status, category, project, due_at,
                           source, notes, created_at, updated_at, completed_at
                    FROM task_ledger
                    WHERE user_id = %s AND status = %s
                    ORDER BY completed_at DESC NULLS LAST, updated_at DESC, id DESC
                    LIMIT %s;
                    """,
                    (user_id, status.strip().lower(), int(limit)),
                )
            else:
                cur.execute(
                    """
                    SELECT id, user_id, title, status, category, project, due_at,
                           source, notes, created_at, updated_at, completed_at
                    FROM task_ledger
                    WHERE user_id = %s
                    ORDER BY updated_at DESC, id DESC
                    LIMIT %s;
                    """,
                    (user_id, int(limit)),
                )
            rows = cur.fetchall()
            return [
                TaskLedgerItem(
                    id=r[0],
                    user_id=r[1],
                    title=r[2],
                    status=r[3],
                    category=r[4] or "geral",
                    project=r[5] or "",
                    due_at=r[6],
                    source=r[7] or "aigis",
                    notes=r[8] or "",
                    created_at=r[9],
                    updated_at=r[10],
                    completed_at=r[11],
                )
                for r in rows
            ]

    async def list_tasks(
        self, status: str | None = None, limit: int = 15, user_id: str = "local:owner"
    ) -> list[TaskLedgerItem]:
        """Lista tarefas no `task_ledger` filtradas opcionalmente por status."""
        return await asyncio.to_thread(self._sync_list_tasks, status, limit, user_id)
