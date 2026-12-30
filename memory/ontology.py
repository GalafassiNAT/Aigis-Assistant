"""Micro-ontologia leve para o Grafo de Conhecimento bi-temporal da Aigis.

Substitui predicados totalmente livres por um vocabulário canônico enxuto (em Python puro,
sem OWL/SPARQL nem triple store separado), reduzindo fragmentação de sinônimos como
`trabalhando_em` / `cria` / `desenvolve` e preparando arestas bi-temporais.
"""

from __future__ import annotations

import re
import unicodedata

ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "user",
        "project",
        "habit",
        "person",
        "tool",
        "goal",
        "concept",
        "note",
        "place",
        "other",
    }
)

CANONICAL_PREDICATES: frozenset[str] = frozenset(
    {
        "desenvolve",
        "usa",
        "estuda",
        "prefere",
        "evita",
        "trabalha_com",
        "depende_de",
        "meta_atual",
        "bloqueado_por",
        "mora_em",
        "tem_habito",
        "conhece",
        "relacionado_a",
        "eh_um",
        "possui",
        "eh_conhecido_como",
        "prefere_ser_chamado_de",
        "eh_apelido_de",
    }
)

# Sinônimos comuns em PT-BR/EN -> predicado canônico único
_PREDICATE_ALIASES: dict[str, str] = {
    "trabalha_em": "desenvolve",
    "trabalhando_em": "desenvolve",
    "cria": "desenvolve",
    "criou": "desenvolve",
    "constroi": "desenvolve",
    "mantem": "desenvolve",
    "builds": "desenvolve",
    "develops": "desenvolve",
    "utiliza": "usa",
    "roda": "usa",
    "uses": "usa",
    "linguagem": "usa",
    "aprende": "estuda",
    "estudando": "estuda",
    "pesquisa": "estuda",
    "studies": "estuda",
    "gosta_de": "prefere",
    "gosta": "prefere",
    "favorito": "prefere",
    "prefers": "prefere",
    "nao_gosta_de": "evita",
    "odeia": "evita",
    "avoids": "evita",
    "parceiro_de": "trabalha_com",
    "colabora_com": "trabalha_com",
    "requer": "depende_de",
    "depends_on": "depende_de",
    "objetivo": "meta_atual",
    "meta": "meta_atual",
    "foca_em": "meta_atual",
    "travado_em": "bloqueado_por",
    "blocked_by": "bloqueado_por",
    "vive_em": "mora_em",
    "habito": "tem_habito",
    "pratica": "tem_habito",
    "amigo_de": "conhece",
    "e_um": "eh_um",
    "is_a": "eh_um",
    "tem": "possui",
    "has": "possui",
    "conhecido_como": "eh_conhecido_como",
    "known_as": "eh_conhecido_como",
    "chamado_de": "prefere_ser_chamado_de",
    "chamar_de": "prefere_ser_chamado_de",
    "nome_preferido": "prefere_ser_chamado_de",
    "apelido_de": "eh_apelido_de",
    "nick_de": "eh_apelido_de",
    "alias_de": "eh_apelido_de",
    "nickname_of": "eh_apelido_de",
}

IDENTITY_ALIAS_PREDICATES: frozenset[str] = frozenset(
    {
        "eh_conhecido_como",
        "eh_apelido_de",
        "prefere_ser_chamado_de",
    }
)

# Pesos ontológicos por predicado para propagação no grafo (Spreading Activation)
PREDICATE_WEIGHTS: dict[str, float] = {
    "eh_apelido_de": 1.0,
    "prefere_ser_chamado_de": 1.0,
    "eh_conhecido_como": 0.95,
    "desenvolve": 0.9,
    "meta_atual": 0.9,
    "usa": 0.85,
    "estuda": 0.85,
    "mora_em": 0.85,
    "bloqueado_por": 0.85,
    "prefere": 0.8,
    "evita": 0.8,
    "depende_de": 0.8,
    "trabalha_com": 0.8,
    "eh_um": 0.8,
    "tem_habito": 0.75,
    "conhece": 0.75,
    "possui": 0.7,
    "relacionado_a": 0.45,
}


def predicate_weight(canonical_predicate: str) -> float:
    """Retorna o peso semântico de proximidade da aresta para o predicado canônico."""
    return PREDICATE_WEIGHTS.get(canonical_predicate, 0.5)

# Predicados de cardinalidade única (novo valor fecha `valid_to` do fato anterior)
SINGLE_VALUE_PREDICATES: frozenset[str] = frozenset(
    {
        "mora_em",
        "meta_atual",
        "eh_um",
        "prefere_ser_chamado_de",
    }
)


def _slugify_predicate(raw: str) -> str:
    norm = unicodedata.normalize("NFKD", (raw or "").strip().lower())
    ascii_only = "".join(ch for ch in norm if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    return slug or "relacionado_a"


def canonicalize_predicate(raw_predicate: str) -> str:
    """Mapeia um predicado livre para o vocabulário canônico da micro-ontologia."""
    slug = _slugify_predicate(raw_predicate)
    if slug in CANONICAL_PREDICATES:
        return slug
    return _PREDICATE_ALIASES.get(slug, "relacionado_a")


def normalize_triplet(
    subject: str,
    predicate: str,
    obj: str,
) -> tuple[str, str, str, str]:
    """Normaliza `(subject, predicate, obj)` retornando `(subj, canonical_pred, obj, raw_pred)`."""
    clean_subj = re.sub(r"\s+", " ", (subject or "").strip())
    clean_obj = re.sub(r"\s+", " ", (obj or "").strip())
    raw_pred = re.sub(r"\s+", " ", (predicate or "").strip())
    canon_pred = canonicalize_predicate(raw_pred)
    return clean_subj, canon_pred, clean_obj, raw_pred


def should_supersede(canonical_predicate: str) -> bool:
    """Indica se um novo tripleto deve encerrar `valid_to` do valor anterior do mesmo sujeito+predicado."""
    return canonical_predicate in SINGLE_VALUE_PREDICATES


def resolve_alias_terms(query_tokens: list[str], triplets: list[object]) -> list[str]:
    """Expande tokens em 1 salto sobre arestas ativas de identidade (`eh_conhecido_como`/`eh_apelido_de`)."""
    lower_tokens = {t.lower() for t in query_tokens if t}
    if not lower_tokens:
        return []

    expanded: list[str] = []
    seen = set(lower_tokens)
    for t in triplets:
        if getattr(t, "valid_to", None) is not None:
            continue
        pred = str(getattr(t, "predicate", "") or "")
        if pred not in IDENTITY_ALIAS_PREDICATES:
            continue
        subj = str(getattr(t, "subject", "") or "").strip()
        obj = str(getattr(t, "object", "") or "").strip()
        sl, ol = subj.lower(), obj.lower()
        if sl in lower_tokens and ol and ol not in seen:
            expanded.append(obj)
            seen.add(ol)
        elif ol in lower_tokens and sl and sl not in seen:
            expanded.append(subj)
            seen.add(sl)
    return expanded
