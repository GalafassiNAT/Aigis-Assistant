"""Política de risk-tiering para escritas automáticas do `CognitiveWorker`.

Evita fadiga de confirmação (auto-aceita preferências/estudos com log) e protege o grafo
contra envenenamento em fatos críticos (identidade, nomes reais, permissões e segredos),
enfileirando-os em `data/pending_facts.jsonl` para revisão humana em lote (digest diário).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PENDING_FACTS_PATH = Path("data/pending_facts.jsonl")

HIGH_RISK_PREDICATES: frozenset[str] = frozenset(
    {
        "eh_apelido_de",
        "prefere_ser_chamado_de",
        "eh_conhecido_como",
        "nome_real",
        "tem_nome_real",
        "identidade",
        "tem_permissao",
        "pode_acessar",
        "credencial",
        "senha",
        "token",
    }
)


def classify_fact_risk(
    subject: str,
    predicate: str,
    obj: str,
    *,
    is_correction: bool = False,
) -> str:
    """Retorna `'high'` (requer revisão humana) ou `'low'` (auto-aceite auditável)."""
    pred_norm = (predicate or "").strip().lower().replace(" ", "_")
    if pred_norm in HIGH_RISK_PREDICATES:
        return "high"
    if is_correction and pred_norm.startswith(("eh_", "tem_nome", "prefere_ser")):
        return "high"
    return "low"


def queue_pending_fact(
    *,
    user_id: str,
    subject: str,
    predicate: str,
    obj: str,
    is_correction: bool = False,
    reason: str = "high_risk_predicate",
    path: Path = PENDING_FACTS_PATH,
) -> dict[str, Any]:
    """Enfileira fato de alto risco para aprovação humana em lote."""
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "status": "pending_human_review",
        "user_id": user_id,
        "subject": subject,
        "predicate": predicate,
        "object": obj,
        "is_correction": is_correction,
        "reason": reason,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_pending_facts(path: Path = PENDING_FACTS_PATH, limit: int = 20) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("status") == "pending_human_review":
            items.append(obj)
    return items[-limit:]
