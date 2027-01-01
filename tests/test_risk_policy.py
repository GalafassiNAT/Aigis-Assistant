"""Testes unitários de `memory/risk_policy.py` (risk-tiering do CognitiveWorker)."""

from pathlib import Path

from memory.risk_policy import classify_fact_risk, queue_pending_fact, read_pending_facts


def test_classify_fact_risk_separates_identity_from_routine() -> None:
    assert classify_fact_risk("Usuário", "eh_apelido_de", "Sam") == "high"
    assert classify_fact_risk("Usuário", "prefere_ser_chamado_de", "Sam") == "high"
    assert classify_fact_risk("Usuário", "nome_real", "Alex") == "high"
    assert classify_fact_risk("convidado", "tem_permissao", "calendar") == "high"
    assert classify_fact_risk("Usuário", "usa", "Python") == "low"
    assert classify_fact_risk("Usuário", "estuda", "Mandarim") == "low"


def test_queue_and_read_pending_facts(tmp_path: Path) -> None:
    p = tmp_path / "pending_facts.jsonl"
    queue_pending_fact(
        user_id="local:owner",
        subject="Usuário",
        predicate="eh_apelido_de",
        obj="Sam",
        is_correction=True,
        path=p,
    )
    rows = read_pending_facts(path=p)
    assert len(rows) == 1
    assert rows[0]["status"] == "pending_human_review"
    assert rows[0]["predicate"] == "eh_apelido_de"
