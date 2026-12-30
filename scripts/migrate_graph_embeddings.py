"""Migração idempotente: canonicaliza tripletos legados e gera embeddings `vector(384)` (0% GPU)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory.embeddings import get_embedding  # noqa: E402
from memory.ontology import canonicalize_predicate  # noqa: E402
from memory.storage import MemoryStorage  # noqa: E402


async def migrate() -> None:
    st = MemoryStorage()
    await st.ensure_rag_schema()

    canonicalized = 0
    embedded = 0
    with st._get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, subject, predicate, object, raw_predicate, embedding IS NULL
            FROM knowledge_triplets
            WHERE valid_to IS NULL
            ORDER BY id ASC;
            """
        )
        rows = cur.fetchall()

        for tid, subj, pred, obj, raw_pred, needs_emb in rows:
            canon = canonicalize_predicate(pred)
            updated_pred = pred
            if canon != pred and pred != "relacionado_a":
                new_raw = raw_pred or pred
                cur.execute(
                    "UPDATE knowledge_triplets SET predicate = %s, raw_predicate = %s WHERE id = %s;",
                    (canon, new_raw, tid),
                )
                updated_pred = canon
                canonicalized += 1

            if needs_emb:
                text = f"{subj} {updated_pred.replace('_', ' ')} {obj}"
                vec = np.array(await asyncio.to_thread(get_embedding, text), dtype=np.float32)
                cur.execute(
                    "UPDATE knowledge_triplets SET embedding = %s WHERE id = %s;",
                    (vec, tid),
                )
                embedded += 1

        conn.commit()
    print(f"Migration OK: scanned={len(rows)} canonicalized={canonicalized} embedded={embedded}")


if __name__ == "__main__":
    asyncio.run(migrate())
