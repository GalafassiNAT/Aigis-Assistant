"""Livro-Razão Temporal (Passado · Presente · Futuro) para o Núcleo da Aigis.

Centraliza consciência contínua do que já foi executado (`activity_sessions` + tarefas
concluídas), do que está acontecendo agora (`state:current_activity` / Hyprland +
mobile + tarefa ativa + telemetria rápida RAM/VRAM) e do que será feito (`task_ledger`
pendente + `daily_briefing`), injetando um resumo compacto (~120 tokens) na cauda da
mensagem sem quebrar o Prefix KV Cache estático na GPU.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import Any

import psutil

from core.bus import EventBus
from memory.storage import MemoryStorage
from perception.activity_watcher import classify_window
from perception.system_atlas import read_amd_vram_usage_mib
from perception.window_providers import detect_window_provider


def _format_duration(seconds: int) -> str:
    secs = max(0, int(seconds))
    if secs < 60:
        return f"{secs}s"
    mins = secs // 60
    if mins < 60:
        return f"{mins}m"
    hours, rem_mins = divmod(mins, 60)
    return f"{hours}h{rem_mins:02d}m"


class TemporalStateLedger:
    """Singleton que compila e mantém em cache TTL o estado Passado/Presente/Futuro."""

    _instance: "TemporalStateLedger | None" = None
    _CACHE_TTL_SECONDS: float = 15.0

    def __init__(self, storage: MemoryStorage | None = None, bus: EventBus | None = None) -> None:
        self.storage = storage or MemoryStorage()
        self.bus = bus or EventBus.get_instance()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    @classmethod
    def get_instance(cls) -> "TemporalStateLedger":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def invalidate_cache(self, user_id: str | None = None) -> None:
        """Invalida cache temporal após mutações de tarefas ou troca de atividade."""
        if user_id is None:
            self._cache.clear()
        else:
            self._cache.pop(user_id, None)

    @staticmethod
    def _read_machine_brief() -> str:
        vm = psutil.virtual_memory()
        used_gib = round((vm.total - vm.available) / (1024**3), 1)
        total_gib = round(vm.total / (1024**3), 1)
        vram = read_amd_vram_usage_mib()
        if vram.get("used_mib") is not None and vram.get("total_mib") is not None:
            return (
                f"RAM {used_gib}/{total_gib}GiB | "
                f"VRAM {vram['used_mib']:.0f}/{vram['total_mib']:.0f}MiB"
            )
        return f"RAM {used_gib}/{total_gib}GiB"

    async def _get_present_activity(self) -> dict[str, Any] | None:
        try:
            cur = await self.bus.get_state("current_activity")
            if isinstance(cur, dict) and cur.get("app_class"):
                return cur
        except Exception:
            pass

        # Fallback ao vivo multiplataforma caso o daemon contínuo não esteja rodando
        info = await detect_window_provider().get_active_window()
        if info is None:
            return None
        cat, proj, prod = classify_window(info.app_class, info.window_title)
        return {
            "app_class": info.app_class,
            "window_title": info.window_title[:120],
            "category": cat,
            "project": proj,
            "is_productive": prod,
            "workspace": info.workspace,
            "started_at": datetime.now().astimezone().isoformat(),
            "live_fallback": True,
        }

    async def _fetch_past(self, user_id: str) -> dict[str, Any]:
        activity_today: dict[str, Any] = {}
        completed_tasks: list[dict[str, str]] = []
        try:
            activity_today = await self.storage.get_activity_summary(days=1, user_id=user_id)
        except Exception:
            pass
        try:
            done_items = await self.storage.list_tasks(status="done", limit=3, user_id=user_id)
            completed_tasks = [{"title": t.title, "project": t.project} for t in done_items]
        except Exception:
            pass
        return {"activity_today": activity_today, "completed_tasks": completed_tasks}

    async def _fetch_present(self, user_id: str) -> dict[str, Any]:
        current_activity = await self._get_present_activity()
        mobile_context: dict[str, Any] | None = None
        in_progress_tasks: list[dict[str, str]] = []
        try:
            mob = await self.bus.get_state("mobile_context")
            if isinstance(mob, dict):
                mobile_context = mob
        except Exception:
            pass
        try:
            active_items = await self.storage.list_tasks(
                status="in_progress", limit=2, user_id=user_id
            )
            in_progress_tasks = [{"title": t.title, "project": t.project} for t in active_items]
        except Exception:
            pass

        machine_brief = await asyncio.to_thread(self._read_machine_brief)
        return {
            "current_activity": current_activity,
            "mobile_context": mobile_context,
            "in_progress_tasks": in_progress_tasks,
            "machine_brief": machine_brief,
        }

    async def _fetch_future(self, user_id: str) -> dict[str, Any]:
        upcoming_lines: list[str] = []
        todo_tasks: list[dict[str, Any]] = []
        try:
            briefing = await self.bus.get_state("daily_briefing")
            if isinstance(briefing, dict) and briefing.get("summary"):
                raw_lines = [ln.strip() for ln in str(briefing["summary"]).splitlines() if ln.strip()]
                upcoming_lines = raw_lines[:3]
        except Exception:
            pass
        try:
            todos = await self.storage.list_tasks(status="todo", limit=4, user_id=user_id)
            todo_tasks = [
                {
                    "id": t.id,
                    "title": t.title,
                    "project": t.project,
                    "due_at": t.due_at.isoformat() if t.due_at else "",
                }
                for t in todos
            ]
        except Exception:
            pass
        return {"upcoming_briefing": upcoming_lines, "todo_tasks": todo_tasks}

    async def compile_state(
        self,
        user_id: str = "local:owner",
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Compila e retorna `{past, present, future}` usando cache TTL de 15s."""
        now = time.monotonic()
        cached = self._cache.get(user_id)
        if not force_refresh and cached is not None and (now - cached[0]) < self._CACHE_TTL_SECONDS:
            return cached[1]

        past, present, future = await asyncio.gather(
            self._fetch_past(user_id),
            self._fetch_present(user_id),
            self._fetch_future(user_id),
        )
        state = {
            "user_id": user_id,
            "compiled_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "past": past,
            "present": present,
            "future": future,
        }
        self._cache[user_id] = (time.monotonic(), state)
        return state

    @staticmethod
    def render_prompt_block(state: dict[str, Any], max_chars: int = 700) -> str:
        """Renderiza o estado Passado/Presente/Futuro dentro do orçamento estrito de caracteres."""
        past = state.get("past") or {}
        present = state.get("present") or {}
        future = state.get("future") or {}

        # 1. Passado
        act = past.get("activity_today") or {}
        past_parts: list[str] = []
        by_cat = act.get("by_category") or {}
        if by_cat:
            cat_str = ", ".join(
                f"{k} {_format_duration(v)}" for k, v in list(by_cat.items())[:3]
            )
            past_parts.append(cat_str)
        done = past.get("completed_tasks") or []
        if done:
            past_parts.append("concluído: " + "; ".join(d["title"] for d in done[:2]))
        past_line = " | ".join(past_parts) if past_parts else "sem sessões consolidadas hoje"

        # 2. Presente
        pres_parts: list[str] = []
        cur = present.get("current_activity")
        if cur:
            proj = cur.get("project") or cur.get("app_class")
            cat = cur.get("category", "geral")
            elapsed_txt = ""
            if cur.get("started_at"):
                try:
                    dt_start = datetime.fromisoformat(str(cur["started_at"]))
                    el_sec = max(0, int((datetime.now().astimezone() - dt_start).total_seconds()))
                    if el_sec >= 60:
                        elapsed_txt = f" ({_format_duration(el_sec)})"
                except Exception:
                    pass
            pres_parts.append(f"foco em {proj} [{cat}]{elapsed_txt}")
        in_prog = present.get("in_progress_tasks") or []
        if in_prog:
            pres_parts.append("ativo: " + "; ".join(t["title"] for t in in_prog[:2]))
        mob = present.get("mobile_context")
        if mob and mob.get("label"):
            pres_parts.append(f"mobile: {mob['label']}")
        if present.get("machine_brief"):
            pres_parts.append(present["machine_brief"])
        present_line = " | ".join(pres_parts) if pres_parts else "ambiente ocioso"

        # 3. Futuro
        fut_parts: list[str] = []
        todos = future.get("todo_tasks") or []
        if todos:
            fut_parts.append("plano: " + "; ".join(t["title"] for t in todos[:3]))
        upcoming = future.get("upcoming_briefing") or []
        if upcoming:
            fut_parts.append("agenda: " + "; ".join(upcoming[:2]))
        future_line = " | ".join(fut_parts) if fut_parts else "nenhuma pendência registrada"

        header = "[Estado Temporal & Operacional — Passado / Presente / Futuro]:"
        footer = "[Fim do Estado Temporal]"
        body_lines = [
            f"- PASSADO (Hoje): {past_line}",
            f"- PRESENTE (Agora): {present_line}",
            f"- FUTURO (Próximos passos): {future_line}",
        ]
        full = "\n".join([header, *body_lines, footer])
        if len(full) <= max_chars:
            return full

        # Garante encerramento limpo e orçamento estrito <= max_chars
        budget = max_chars - len(header) - len(footer) - 2
        body_str = "\n".join(body_lines)
        if budget > 6 and len(body_str) > budget:
            body_str = body_str[: budget - 3].rstrip() + "..."
        return f"{header}\n{body_str}\n{footer}"

    async def get_prompt_block(self, user_id: str = "local:owner") -> str:
        """Retorna bloco temporal pronto para injeção na cauda do prompt."""
        try:
            state = await self.compile_state(user_id=user_id)
            return self.render_prompt_block(state)
        except Exception:
            return ""
