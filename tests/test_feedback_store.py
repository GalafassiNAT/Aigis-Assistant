"""Testes unitários do feedback humano (reações Discord) e fila de candidatos DPO."""

from pathlib import Path

from memory.feedback_store import (
    append_dpo_candidates,
    read_recent_reaction_feedback,
    record_reaction_feedback,
)


def test_record_and_read_reaction_feedback(tmp_path: Path) -> None:
    p = tmp_path / "real_feedback.jsonl"
    record_reaction_feedback(label="positive", prompt="Oi", response="Olá!", message_id=1, path=p)
    record_reaction_feedback(label="negative", prompt="Qual meu nome?", response="Errado", message_id=2, path=p)

    negs = read_recent_reaction_feedback(label="negative", limit=5, path=p)
    assert len(negs) == 1
    assert negs[0]["rejected"] == "Errado"

    pos = read_recent_reaction_feedback(label="positive", limit=5, path=p)
    assert len(pos) == 1
    assert pos[0]["chosen"] == "Olá!"


def test_append_dpo_candidates_marks_pending_human_review(tmp_path: Path) -> None:
    p = tmp_path / "dpo_candidates.jsonl"
    count = append_dpo_candidates(
        [
            {
                "prompt": "Qual meu nome?",
                "rejected": "Errado",
                "proposed_chosen": "Seu nome real é Alex.",
                "question_to_user": "Essa resposta teria sido melhor?",
            },
            {"prompt": "", "rejected": "ignorado", "proposed_chosen": "x"},
        ],
        model="aigis-qwen36-c32",
        path=p,
    )
    assert count == 1
    text = p.read_text(encoding="utf-8")
    assert '"status": "pending_human_review"' in text
    assert '"model": "aigis-qwen36-c32"' in text
