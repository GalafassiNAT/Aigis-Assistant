"""Política de capacidades (Capability Tiers) por principal autenticado.

Dono (`local:*` ou vazio no CLI) mantém acesso completo.
Convidados externos (`discord:<id>`, etc.) recebem apenas ferramentas públicas seguras
— bloqueando OS, shell, arquivos locais, Google Workspace, Obsidian e `SOUL.md`
mesmo contra prompt injection indireta dentro do sandbox `bubblewrap`.
"""

from __future__ import annotations

PUBLIC_GUEST_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "fetch_url",
    }
)


def is_owner_principal(user_id: str | None) -> bool:
    uid = (user_id or "").strip()
    return not uid or uid.startswith("local:")


def allowed_tools_for_user(user_id: str | None) -> set[str] | None:
    """Retorna `None` (acesso total ao dono) ou allowlist + grants ativos assinados pelo dono."""
    if is_owner_principal(user_id):
        return None
    from core.grants import active_scopes_for_user

    return set(PUBLIC_GUEST_TOOLS) | active_scopes_for_user(user_id or "")


def is_tool_allowed(func_name: str, user_id: str | None) -> bool:
    allowed = allowed_tools_for_user(user_id)
    return allowed is None or func_name in allowed
