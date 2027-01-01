"""Armazenamento leve de feedback humano (reações Discord) e candidatos DPO do IdleDreamer.

Mantém tudo em JSONL local (gitignored em `data/training/`) para revisão humana semanal
antes de qualquer rodada de treinamento (zero auto-treino cego).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REAL_FEEDBACK_PATH = Path("data/training/real_feedback.jsonl")
DPO_CANDIDATES_PATH = Path("data/training/dpo_candidates.jsonl")


def record_reaction_feedback(
    *,
    label: str,
    prompt: str,
    response: str,
    message_id: int | None = None,
    channel: str = "",
    path: Path = REAL_FEEDBACK_PATH,
) -> dict[str, Any]:
    """Registra reação `positive` (👍) ou `negative` (👎) do dono."""
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
        "label": label,
        "prompt": prompt.strip(),
        "chosen" if label == "positive" else "rejected": response.strip(),
        "message_id": message_id,
        "channel": channel,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_recent_reaction_feedback(
    *,
    label: str | None = None,
    limit: int = 6,
    path: Path = REAL_FEEDBACK_PATH,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if label and item.get("label") != label:
            continue
        rows.append(item)
    return rows[-limit:]


def append_dpo_candidates(
    candidates: list[dict[str, Any]],
    *,
    model: str = "",
    path: Path = DPO_CANDIDATES_PATH,
) -> int:
    """Salva candidatos propostos pelo IdleDreamer aguardando confirmação humana."""
    valid = [
        c for c in candidates
        if isinstance(c, dict)
        and str(c.get("prompt") or "").strip()
        and str(c.get("proposed_chosen") or "").strip()
        and str(c.get("rejected") or "").strip()
    ]
    if not valid:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()  # noqa: UP017
    with path.open("a", encoding="utf-8") as fh:
        for cand in valid:
            record = {
                "timestamp": ts,
                "status": "pending_human_review",
                "model": model,
                "prompt": str(cand["prompt"]).strip(),
                "rejected": str(cand["rejected"]).strip(),
                "proposed_chosen": str(cand["proposed_chosen"]).strip(),
                "question_to_user": str(cand.get("question_to_user") or "").strip(),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(valid)
