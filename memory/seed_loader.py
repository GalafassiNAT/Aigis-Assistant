"""Carregador opcional e idempotente de semente privada e hábitos configuráveis.

Princípio arquitetural (Factor III - Config):
- O repositório não embute dados pessoais, apelidos, projetos nem rotinas fixas.
- Se `data/user_seed.json` (ou `AIGIS_USER_SEED_PATH`) não existir, o sistema opera
  normalmente com identidade neutra e aprende fatos/hábitos organicamente via diálogo
  e conectores (Google/Obsidian).
- Se uma semente opcional existir, `load_user_seed()`, `get_owner_identity()`,
  `load_tracked_habits()` e `apply_seed_to_memory()` hidratam persona, hábitos e grafo
  de forma idempotente sem contaminar o código versionado.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from loguru import logger

from core.context import get_local_user

DEFAULT_SEED_PATH = Path(os.getenv("AIGIS_USER_SEED_PATH", "data/user_seed.json"))
DEFAULT_HABITS_PATH = Path(os.getenv("AIGIS_HABITS_PATH", "data/habits.json"))
DEFAULT_URGENT_EMAIL_KEYWORDS: tuple[str, ...] = ("importante", "urgente", "prioridade", "alerta")
DEFAULT_PROACTIVE_TOPICS: list[str] = [r"\baigis\b"]


def _resolve_seed_path(seed_path: Path | None = None) -> Path:
    if seed_path is not None:
        return Path(seed_path)
    env_path = (os.getenv("AIGIS_USER_SEED_PATH") or "").strip()
    return Path(env_path) if env_path else DEFAULT_SEED_PATH


def _resolve_habits_path(habits_path: Path | None = None) -> Path:
    if habits_path is not None:
        return Path(habits_path)
    env_path = (os.getenv("AIGIS_HABITS_PATH") or "").strip()
    return Path(env_path) if env_path else DEFAULT_HABITS_PATH


def load_user_seed(seed_path: Path | None = None) -> dict[str, Any]:
    """Lê a semente privada opcional do usuário; retorna `{}` se ausente ou inválida."""
    target = _resolve_seed_path(seed_path).expanduser()
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[SeedLoader] Falha ao ler semente opcional em {target}: {e}")
        return {}


def get_owner_identity(seed_path: Path | None = None) -> dict[str, str]:
    """Resolve identidade do dono por prioridade: `.env` > semente opcional > SO."""
    seed = load_user_seed(seed_path)
    local_user = get_local_user()

    owner_name = (
        (os.getenv("AIGIS_OWNER_NAME") or "").strip()
        or str(seed.get("owner_name") or "").strip()
        or local_user.name
    )
    preferred_nick = (
        (os.getenv("AIGIS_OWNER_NICK") or "").strip()
        or str(seed.get("preferred_nick") or "").strip()
    )
    honorific = (
        (os.getenv("AIGIS_HONORIFIC") or "").strip()
        or str(seed.get("honorific") or "").strip()
    )
    hardware_summary = str(seed.get("hardware_summary") or "").strip()

    return {
        "owner_name": owner_name,
        "preferred_nick": preferred_nick,
        "honorific": honorific,
        "hardware_summary": hardware_summary,
    }


def _normalize_habit_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    name = str(entry.get("name") or "").strip()
    if not name:
        return None
    raw_id = str(entry.get("id") or name.lower().replace(" ", "_")).strip()
    habit_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw_id.lower()).strip("_")
    if not habit_id:
        return None

    keywords_raw = entry.get("keywords") or [name.lower()]
    keywords = [str(k).strip().lower() for k in keywords_raw if str(k).strip()]
    if not keywords:
        keywords = [name.lower()]

    return {
        "id": habit_id,
        "name": name,
        "keywords": keywords,
        "start_hhmm": str(entry.get("start_hhmm") or "09:00").strip(),
        "end_hhmm": str(entry.get("end_hhmm") or "22:00").strip(),
        "weekdays_only": bool(entry.get("weekdays_only", False)),
        "min_minutes": max(1, int(entry.get("min_minutes", 15))),
        "channel": str(entry.get("channel") or "aigis-agenda").strip(),
    }


def load_tracked_habits(
    habits_path: Path | None = None,
    seed_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Carrega hábitos monitorados de `data/habits.json` ou de `initial_habits` da semente."""
    target = _resolve_habits_path(habits_path).expanduser()
    raw_entries: Any = None
    if target.exists():
        try:
            parsed = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                raw_entries = parsed.get("habits", [])
            elif isinstance(parsed, list):
                raw_entries = parsed
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[SeedLoader] Falha ao ler hábitos em {target}: {e}")
            raw_entries = None

    if not raw_entries:
        seed = load_user_seed(seed_path)
        raw_entries = seed.get("initial_habits", [])

    if not isinstance(raw_entries, list):
        return []

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in raw_entries:
        norm = _normalize_habit_entry(item)
        if norm and norm["id"] not in seen_ids:
            seen_ids.add(norm["id"])
            normalized.append(norm)
    return normalized


def load_urgent_email_keywords(seed_path: Path | None = None) -> tuple[str, ...]:
    """Carrega palavras-chave de e-mail urgente: `.env` > semente opcional > padrão neutro."""
    env_raw = (os.getenv("AIGIS_URGENT_EMAIL_KEYWORDS") or "").strip()
    if env_raw:
        items = tuple(dict.fromkeys(k.strip().lower() for k in env_raw.split(",") if k.strip()))
        if items:
            return items

    seed = load_user_seed(seed_path)
    raw = seed.get("urgent_email_keywords")
    if isinstance(raw, list):
        items = tuple(dict.fromkeys(str(k).strip().lower() for k in raw if str(k).strip()))
        if items:
            return items

    return DEFAULT_URGENT_EMAIL_KEYWORDS


def load_proactive_topics(seed_path: Path | None = None) -> list[str]:
    """Carrega padrões regex de intervenção proativa: `.env` > semente opcional > padrão neutro."""
    import re

    def _sanitize(patterns: list[str]) -> list[str]:
        cleaned: list[str] = []
        for p in patterns:
            pat = p.strip()
            if not pat:
                continue
            try:
                re.compile(pat)
                cleaned.append(pat)
            except re.error:
                cleaned.append(re.escape(pat))
        return list(dict.fromkeys(cleaned))

    env_raw = (os.getenv("AIGIS_PROACTIVE_TOPICS") or "").strip()
    if env_raw:
        items = _sanitize(env_raw.split(","))
        if items:
            return items

    seed = load_user_seed(seed_path)
    raw = seed.get("proactive_topics")
    if isinstance(raw, list):
        items = _sanitize([str(x) for x in raw])
        if items:
            return items

    return list(DEFAULT_PROACTIVE_TOPICS)


async def apply_seed_to_memory(
    seed_path: Path | None = None,
    storage: Any | None = None,
    persona_path: Path | None = None,
    habits_path: Path | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Aplica opcionalmente uma semente privada na persona, hábitos e grafo de memória (idempotente)."""
    seed = load_user_seed(seed_path)
    if not seed:
        return {"seeded": False, "reason": "no_seed_file"}

    from core.persona import PERSONA_STATE_FILE, PersonaManager

    target_persona = Path(persona_path) if persona_path is not None else PERSONA_STATE_FILE
    persona_mgr = PersonaManager(state_path=target_persona)
    state = persona_mgr.load_state()

    changed_persona = False
    if seed.get("relationship_summary") and state.get("relationship_summary") != seed["relationship_summary"]:
        state["relationship_summary"] = str(seed["relationship_summary"]).strip()
        changed_persona = True

    if "honorific" in seed:
        seed_hon = str(seed.get("honorific") or "").strip()
        if state.get("honorific", "") != seed_hon:
            state["honorific"] = seed_hon
            changed_persona = True

    seed_vocab = [str(v).strip() for v in (seed.get("shared_vocabulary") or []) if str(v).strip()]
    if seed_vocab:
        existing_vocab = list(state.get("shared_vocabulary") or [])
        existing_lower = {v.lower() for v in existing_vocab}
        added_vocab = [v for v in seed_vocab if v.lower() not in existing_lower]
        if added_vocab:
            state["shared_vocabulary"] = existing_vocab + added_vocab
            changed_persona = True

    if changed_persona:
        persona_mgr.save_state(state)

    # 2. Hábitos configuráveis em JSON local
    habits_added = 0
    raw_initial_habits = seed.get("initial_habits") or []
    if isinstance(raw_initial_habits, list) and raw_initial_habits:
        target_habits = _resolve_habits_path(habits_path).expanduser()
        existing_habits = load_tracked_habits(habits_path=target_habits, seed_path=Path("__none__"))
        by_id = {h["id"]: h for h in existing_habits}
        for raw_h in raw_initial_habits:
            norm = _normalize_habit_entry(raw_h)
            if norm and norm["id"] not in by_id:
                by_id[norm["id"]] = norm
                existing_habits.append(norm)
                habits_added += 1
        if habits_added > 0 or not target_habits.exists():
            target_habits.parent.mkdir(parents=True, exist_ok=True)
            target_habits.write_text(
                json.dumps(existing_habits, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    # 3. Fatos iniciais no grafo PostgreSQL (opcional e tolerante a DB offline)
    facts_added = 0
    raw_facts = seed.get("initial_facts") or []
    if storage is not None and isinstance(raw_facts, list) and raw_facts:
        uid = user_id or get_local_user().user_id
        try:
            existing_triplets = await storage.get_all_triplets(user_id=uid)
            existing_keys = {
                (
                    str(getattr(t, "subject", "")).strip().lower(),
                    str(getattr(t, "predicate", "")).strip().lower(),
                    str(getattr(t, "object", "")).strip().lower(),
                )
                for t in existing_triplets
            }
            for fact in raw_facts:
                if not isinstance(fact, dict):
                    continue
                subj = str(fact.get("subject") or "").strip()
                pred = str(fact.get("predicate") or "").strip()
                obj = str(fact.get("object") or "").strip()
                if not (subj and pred and obj):
                    continue
                key = (subj.lower(), pred.lower(), obj.lower())
                if key not in existing_keys:
                    await storage.add_triplet(subj, pred, obj, user_id=uid)
                    existing_keys.add(key)
                    facts_added += 1
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[SeedLoader] Grafo indisponível durante seed opcional: {e}")

    return {
        "seeded": True,
        "persona_updated": changed_persona,
        "habits_added": habits_added,
        "facts_added": facts_added,
    }


if __name__ == "__main__":
    from memory.storage import MemoryStorage

    async def _cli_main() -> None:
        storage_inst = MemoryStorage()
        res = await apply_seed_to_memory(storage=storage_inst)
        print(json.dumps(res, ensure_ascii=False, indent=2))

    asyncio.run(_cli_main())
