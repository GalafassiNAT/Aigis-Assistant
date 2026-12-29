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
}

# Predicados de cardinalidade única (novo valor fecha `valid_to` do fato anterior)
SINGLE_VALUE_PREDICATES: frozenset[str] = frozenset(
    {
        "mora_em",
        "meta_atual",
        "eh_um",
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
