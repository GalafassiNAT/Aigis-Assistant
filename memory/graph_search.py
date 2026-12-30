"""Busca no Grafo de Conhecimento via Spreading Activation ponderada (0% GPU).

Combina sementes densas (`pgvector`) e lexicais (`tsvector` OR) e propaga ativação
sobre arestas ativas (`valid_to IS NULL`) com:
- Peso da aresta: `confidence * recency_factor * predicate_weight`
- Amortecimento por salto (`damping`) e normalização pelo grau (`1 / sqrt(degree)`)
  para evitar que super-nós (ex.: `local:owner`) inundem o contexto.
- Parada automática por correlação mínima (`min_activation`), sem corte rígido em 2 saltos,
  mantendo apenas `max_visits` como guarda anti-ciclo.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from memory.ontology import predicate_weight


def _edge_id(t: Any) -> str:
    tid = getattr(t, "id", None)
    if tid is not None:
        return f"id:{tid}"
    return f"{getattr(t, 'subject', '')}|{getattr(t, 'predicate', '')}|{getattr(t, 'object', '')}"


def _node_key(name: str) -> str:
    return (name or "").strip().lower()


def _edge_weight(triplet: Any, recency_fn: Callable[[Any], float]) -> float:
    conf = float(getattr(triplet, "confidence", 1.0) or 1.0)
    pred = str(getattr(triplet, "predicate", "") or "")
    rec = recency_fn(getattr(triplet, "created_at", None))
    return max(0.05, conf * rec * predicate_weight(pred))


def spread_activation(
    seed_items: list[tuple[float, Any]],
    all_triplets: list[Any],
    recency_fn: Callable[[Any], float],
    damping: float = 0.62,
    min_activation: float = 0.14,
    limit: int = 10,
    max_visits: int = 200,
) -> list[tuple[float, Any]]:
    """Propaga ativação ponderada a partir de sementes `(score, triplet)` até `score < min_activation`."""
    active_triplets = [t for t in all_triplets if getattr(t, "valid_to", None) is None]
    if not active_triplets or not seed_items:
        return []

    # Adjacência não-direcionada em memória (< 1 ms para milhares de tripletos)
    adj: dict[str, list[Any]] = defaultdict(list)
    edge_map: dict[str, Any] = {}
    for t in active_triplets:
        eid = _edge_id(t)
        edge_map[eid] = t
        sk = _node_key(str(getattr(t, "subject", "")))
        ok = _node_key(str(getattr(t, "object", "")))
        if sk:
            adj[sk].append(t)
        if ok and ok != sk:
            adj[ok].append(t)

    node_activation: dict[str, float] = {}
    edge_activation: dict[str, float] = {}
    frontier: list[tuple[float, str]] = []

    for base_score, t in seed_items:
        if getattr(t, "valid_to", None) is not None:
            continue
        score = max(0.0, float(base_score))
        if score < min_activation:
            continue
        eid = _edge_id(t)
        edge_map.setdefault(eid, t)
        if score > edge_activation.get(eid, 0.0):
            edge_activation[eid] = score
        w = _edge_weight(t, recency_fn)
        for nk in (
            _node_key(str(getattr(t, "subject", ""))),
            _node_key(str(getattr(t, "object", ""))),
        ):
            if not nk:
                continue
            cand = score * w
            if cand > node_activation.get(nk, 0.0):
                node_activation[nk] = cand
                frontier.append((cand, nk))

    visits = 0
    while frontier and visits < max_visits:
        frontier.sort(key=lambda item: item[0], reverse=True)
        cur_score, cur_node = frontier.pop(0)
        if cur_score < min_activation:
            break
        if cur_score < node_activation.get(cur_node, 0.0) - 1e-9:
            continue
        visits += 1

        neighbors = adj.get(cur_node, [])
        deg_norm = 1.0 / math.sqrt(max(1, len(neighbors)))
        for edge in neighbors:
            eid = _edge_id(edge)
            w = _edge_weight(edge, recency_fn)
            prop_edge_score = cur_score * damping * w * deg_norm
            if prop_edge_score < min_activation:
                continue
            if prop_edge_score > edge_activation.get(eid, 0.0):
                edge_activation[eid] = prop_edge_score
                edge_map[eid] = edge

            sk = _node_key(str(getattr(edge, "subject", "")))
            ok = _node_key(str(getattr(edge, "object", "")))
            next_node = ok if cur_node == sk else sk
            if next_node and prop_edge_score > node_activation.get(next_node, 0.0):
                node_activation[next_node] = prop_edge_score
                frontier.append((prop_edge_score, next_node))

    ranked = [(score, edge_map[eid]) for eid, score in edge_activation.items() if eid in edge_map]
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return ranked[:limit]
