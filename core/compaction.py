"""Compactação determinística de histórico antes da poda de contexto (0% GPU / 0 ms de LLM).

Quando o histórico ultrapassa `max_chars`, em vez de descartar turnos antigos no escuro,
extrai um resumo enxuto (<= 600 chars) dos turnos removidos e mantém em `msgs[1]` —
preservando `system[0]` (Prefix KV Cache) e a última mensagem `user` (invariante Jinja).
"""

from __future__ import annotations

from typing import Any

COMPACTION_MARKER = "[Resumo de turnos anteriores]"
MAX_COMPACTION_CHARS = 600


def _estimate_chars(msgs: list[dict[str, Any]]) -> int:
    return sum(len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or "")) for m in msgs)


def _is_compaction_msg(msg: dict[str, Any]) -> bool:
    return msg.get("role") == "user" and str(msg.get("content") or "").startswith(COMPACTION_MARKER)


def _condense_entry(msg: dict[str, Any]) -> str:
    role = msg.get("role") or ""
    if role == "tool":
        return ""
    if msg.get("tool_calls"):
        names = [
            str(tc.get("function", {}).get("name") or "")
            for tc in (msg.get("tool_calls") or [])
        ]
        names = [n for n in names if n]
        return f"tools({', '.join(names)})" if names else ""
    text = " ".join(str(msg.get("content") or "").split())
    if not text:
        return ""
    prefix = "U" if role == "user" else "A"
    return f"{prefix}: {text[:90]}"


def _pop_oldest_non_summary(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove a entrada mais antiga (pulando o resumo em `msgs[1]`) sem tocar na última query `user`."""
    start_idx = 2 if len(msgs) > 2 and _is_compaction_msg(msgs[1]) else 1
    if len(msgs) <= start_idx + 1:
        return []
    last_user_idx = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    if last_user_idx <= start_idx:
        return []
    removed = [msgs.pop(start_idx)]
    while (
        removed[0].get("tool_calls")
        and len(msgs) > start_idx + 1
        and msgs[start_idx].get("role") == "tool"
    ):
        if max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1) <= start_idx:
            break
        removed.append(msgs.pop(start_idx))
    return removed


def compact_messages_for_budget(msgs: list[dict[str, Any]], max_chars: int) -> int:
    """Compacta turnos antigos em um único bloco curto até caber em `max_chars`."""
    evicted_snippets: list[str] = []
    removed_count = 0

    while _estimate_chars(msgs) > max_chars:
        batch = _pop_oldest_non_summary(msgs)
        if not batch:
            break
        removed_count += len(batch)
        for item in batch:
            snippet = _condense_entry(item)
            if snippet:
                evicted_snippets.append(snippet)

    if not evicted_snippets:
        return removed_count

    existing = ""
    if len(msgs) > 1 and _is_compaction_msg(msgs[1]):
        existing = str(msgs[1].get("content") or "").replace(COMPACTION_MARKER, "").strip()
        msgs.pop(1)

    combined = "\n".join(filter(None, [existing, *evicted_snippets]))
    if len(combined) > MAX_COMPACTION_CHARS:
        combined = "…" + combined[-MAX_COMPACTION_CHARS:]

    msgs.insert(1, {"role": "user", "content": f"{COMPACTION_MARKER}\n{combined}"})
    return removed_count
