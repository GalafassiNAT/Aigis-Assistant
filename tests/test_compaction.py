"""Testes unitários de `core/compaction.py` (resumo determinístico antes da poda)."""

from core.compaction import COMPACTION_MARKER, MAX_COMPACTION_CHARS, compact_messages_for_budget


def test_compaction_preserves_system_last_user_and_summarizes_evicted() -> None:
    msgs = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Primeiro pedido sobre plano de estudos em Mandarim"},
        {"role": "assistant", "content": "Resposta longa " + ("detalhe " * 80)},
        {"role": "user", "content": "Segundo pedido sobre arquitetura"},
        {"role": "assistant", "content": "Outra resposta longa " + ("info " * 80)},
        {"role": "user", "content": "Pergunta atual que deve ficar intacta"},
    ]
    removed = compact_messages_for_budget(msgs, max_chars=400)
    assert removed >= 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["content"].startswith(COMPACTION_MARKER)
    assert "Mandarim" in msgs[1]["content"]
    assert msgs[-1]["content"] == "Pergunta atual que deve ficar intacta"
    assert len(msgs[1]["content"]) <= MAX_COMPACTION_CHARS + len(COMPACTION_MARKER) + 5


def test_compaction_keeps_single_summary_block_on_repeated_calls() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "turn 1 " * 40},
        {"role": "assistant", "content": "ans 1 " * 40},
        {"role": "user", "content": "turn 2 " * 40},
        {"role": "assistant", "content": "ans 2 " * 40},
        {"role": "user", "content": "final"},
    ]
    compact_messages_for_budget(msgs, max_chars=250)
    compact_messages_for_budget(msgs, max_chars=250)
    summary_blocks = [m for m in msgs if str(m.get("content") or "").startswith(COMPACTION_MARKER)]
    assert len(summary_blocks) == 1
    assert msgs[-1]["content"] == "final"
