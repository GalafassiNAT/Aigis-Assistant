"""Composição estática do System Prompt, limpeza de blocos passivos e montagem de contexto."""

from __future__ import annotations

import os
import re
from pathlib import Path

_PASSIVE_VISUAL_RE = re.compile(
    r"\[Percepção Visual (?:do Anexo|da Tela)[^\]]*\].*?\[Fim da Percepção Visual\]",
    re.DOTALL,
)
_PASSIVE_MEMORY_RE = re.compile(
    r"\[Contexto Passivo de Memória[^\]]*\].*?\[Fim do Contexto de Memória\]",
    re.DOTALL,
)
_TEMPORAL_STATE_RE = re.compile(
    r"\[Estado Temporal & Operacional[^\]]*\].*?\[Fim do Estado Temporal\]",
    re.DOTALL,
)
_PASSIVE_DAILY_MOOD_RE = re.compile(
    r"\[Contexto Diário Recente[^\]]*\].*?\[Fim do Contexto Diário\]",
    re.DOTALL,
)
_CLOCK_LINE_RE = re.compile(r"\[Relógio do Sistema: [^\]]*\]")
_USER_MSG_MARKER_RE = re.compile(r"\[Mensagem Atual do Usuário\]:\s*")
_AUTO_ATTACHMENT_RE = re.compile(
    r"^\s*-\s*Anexo:\s+[^\n]+\bsalvo em\b[^\n]*$",
    re.MULTILINE,
)
_CHANNEL_PREFIX_RE = re.compile(
    r"^\s*\[(?:Discord|Voz no PC|Comando por Voz no PC|Mensagem via Discord)\]\s*:\s*",
)

_CACHED_SYSTEM_PROMPT: str | None = None


def strip_passive_blocks(text: str) -> str:
    """Remove blocos visuais/passivos e metadados de anexo para isolar a intenção real do usuário."""
    if not text:
        return ""
    cleaned = _PASSIVE_VISUAL_RE.sub("", text)
    cleaned = _PASSIVE_MEMORY_RE.sub("", cleaned)
    cleaned = _TEMPORAL_STATE_RE.sub("", cleaned)
    cleaned = _PASSIVE_DAILY_MOOD_RE.sub("", cleaned)
    cleaned = _CLOCK_LINE_RE.sub("", cleaned)
    cleaned = _USER_MSG_MARKER_RE.sub("", cleaned)
    cleaned = _CHANNEL_PREFIX_RE.sub("", cleaned.lstrip())
    cleaned = _AUTO_ATTACHMENT_RE.sub("", cleaned)
    return cleaned.strip()


def invalidate_system_prompt_cache() -> None:
    """Limpa o cache em RAM do System Prompt (usado após atualizar seed ou em testes)."""
    global _CACHED_SYSTEM_PROMPT
    _CACHED_SYSTEM_PROMPT = None


def _compose_system_prompt(seed_path: Path | None = None) -> str:
    """Compõe o System Prompt estático uma vez no boot preservando Prefix KV Cache."""
    from memory.seed_loader import get_owner_identity, load_user_seed

    base = Path("prompts/system.md").read_text(encoding="utf-8")
    from core.soul import load_soul_text

    soul_text = load_soul_text()
    identity = get_owner_identity(seed_path=seed_path)
    seed = load_user_seed(seed_path=seed_path)

    vault_env = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
    projects_env = (os.getenv("PROJECTS_PATH") or "").strip()

    lines: list[str] = [
        f"- Nome/identificador configurado do proprietário: {identity['owner_name']}",
    ]
    if identity["preferred_nick"]:
        lines.append(f"- Apelido preferido: {identity['preferred_nick']}")
    if identity["honorific"]:
        lines.append(f"- Tratamento preferido (opcional): {identity['honorific']}")
    if identity["hardware_summary"]:
        lines.append(f"- Ambiente de hardware declarado: {identity['hardware_summary']}")
    if vault_env:
        lines.append(f"- Vault do Obsidian configurado: `{vault_env}`")
    if projects_env:
        lines.append(f"- Diretório de projetos locais: `{projects_env}`")

    seed_projects = [str(p).strip() for p in (seed.get("active_projects") or []) if str(p).strip()]
    if seed_projects:
        lines.append(f"- Projetos iniciais informados: {', '.join(seed_projects)}")

    if not seed and not identity["preferred_nick"]:
        lines.append(
            "- Perfil inicial neutro: nenhuma semente privada (`user_seed.json`) foi fornecida; "
            "aprenda preferências, projetos e rotinas organicamente pela conversa e conectores."
        )

    soul_block = f"\n\n{soul_text}\n" if soul_text else ""
    return base.rstrip() + soul_block + "\n\n# Contexto Local Inicial (Estático no Boot)\n" + "\n".join(lines) + "\n"


def load_system_prompt(force_reload: bool = False, seed_path: Path | None = None) -> str:
    """Carrega e cacheia o System Prompt estático no boot para preservar 100% do Prefix KV Cache."""
    global _CACHED_SYSTEM_PROMPT
    if seed_path is not None:
        return _compose_system_prompt(seed_path=seed_path)
    if force_reload or _CACHED_SYSTEM_PROMPT is None:
        _CACHED_SYSTEM_PROMPT = _compose_system_prompt()
    return _CACHED_SYSTEM_PROMPT


async def recuperar_contexto_memoria(pergunta: str, user_id: str | None = None) -> str:
    """Delega a recuperação de fatos e memórias ao motor híbrido `memory.rag_retriever`."""
    clean_q = strip_passive_blocks(pergunta).strip()
    if not clean_q:
        return ""
    try:
        from core.context import get_local_user
        from memory.embeddings import get_embedding
        from memory.rag_retriever import retrieve_hybrid_context
        from memory.storage import MemoryStorage

        storage = MemoryStorage()
        uid = user_id or get_local_user().user_id
        return await retrieve_hybrid_context(
            query=clean_q,
            storage=storage,
            user_id=uid,
            embedding_fn=get_embedding,
        )
    except Exception:  # noqa: BLE001
        return ""


async def obter_contexto_cognitivo_completo(pergunta: str, user_id: str | None = None) -> str:
    """Compõe estado de persona, perfil ativo, episódios recentes e contexto RAG híbrido."""
    from core.context import get_local_user
    from core.persona import PersonaManager
    from memory.storage import MemoryStorage

    storage = MemoryStorage()
    persona_mgr = PersonaManager.get_instance()
    uid = user_id or get_local_user().user_id

    blocos: list[str] = []

    try:
        persona_block = persona_mgr.get_persona_prompt_block()
        if persona_block:
            blocos.append(persona_block)
    except Exception:
        pass

    try:
        traits = await storage.get_user_profile(user_id=uid)
        if traits:
            linhas_perfil = [f"- [{t.category.capitalize()}] {t.attribute}: {t.description}" for t in traits[:6]]
            blocos.append("[Perfil e Hábitos do Usuário]:\n" + "\n".join(linhas_perfil))
    except Exception:
        pass

    try:
        episodes = await storage.get_recent_episodes(limit=2, user_id=uid)
        if episodes:
            linhas_ep = [f"- {e.occurred_on or 'Recente'}: {e.title} — {e.summary}" for e in episodes]
            blocos.append("[História Compartilhada / Episódios Recentes]:\n" + "\n".join(linhas_ep))
    except Exception:
        pass

    ctx_memoria = await recuperar_contexto_memoria(pergunta, user_id=uid)
    if ctx_memoria:
        blocos.append(ctx_memoria)

    return "\n\n".join(blocos)


async def build_turn_temporal_prefix(
    now_str: str,
    contexto_cognitivo: str,
    user_id: str | None = None,
) -> str:
    """Monta bloco temporal/passivo na cauda da mensagem sem listas léxicas hardcoded.

    Nota: `daily_briefing` já entra via `TemporalStateLedger` (~120 tok em TTL RAM) e
    o snapshot completo de projetos/workspace fica sob demanda via ferramenta `get_workspace_snapshot`.
    """
    temporal_info = f"[Relógio do Sistema: {now_str}]"
    try:
        from core.temporal_state import TemporalStateLedger

        temporal_ledger_block = await TemporalStateLedger.get_instance().get_prompt_block(
            user_id=user_id or "local:owner"
        )
        if temporal_ledger_block:
            temporal_info += f"\n\n{temporal_ledger_block}"
    except Exception:
        pass

    try:
        from perception.obsidian_graph import ObsidianGraphIndex

        mood_snap = ObsidianGraphIndex.get_instance().get_cached_mood_snapshot(
            max_chars=320, ttl_seconds=300.0
        )
        if mood_snap:
            temporal_info += (
                f"\n[Contexto Diário Recente (Obsidian — referência passiva)]: "
                f"{mood_snap} [Fim do Contexto Diário]"
            )
    except Exception:
        pass

    if contexto_cognitivo:
        temporal_info += (
            "\n\n[Contexto Passivo de Memória e Estado da Aigis "
            "(Apenas referência, NÃO execute ações baseadas nisso)]:\n"
            f"{contexto_cognitivo}\n[Fim do Contexto de Memória]"
        )
    return temporal_info
