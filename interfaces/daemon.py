"""Daemon Autônomo Always-On da Aigis (0% GPU / <100 MB RAM).

Executa continuamente independente do bot do Discord e mesmo quando o `llama-server`
está desligado, mantendo:
1. Vigilância de foco e atividades via Hyprland IPC (`ActivityWatcher`);
2. Atualização periódica de projetos (`SystemAtlas`) e workspace Obsidian (`WorkspaceHub`);
3. Triagem proativa de agenda, e-mails, hábitos e desvio de foco (`ProactiveLifeHub`);
4. Reflexão cognitiva em segundo plano (`process_timeline_batch`) quando o LLM está online.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from loguru import logger

from core.bus import (
    STREAM_ASYNC_JOBS,
    STREAM_MOBILE_EVENTS,
    EventBus,
)
from core.proactive_hub import ProactiveLifeHub
from core.temporal_state import TemporalStateLedger
from core.workspace_hub import WorkspaceHub
from memory.idle_dreamer import IdleDreamer
from memory.storage import MemoryStorage
from memory.worker import process_timeline_batch
from perception.activity_watcher import ActivityWatcher
from perception.system_atlas import SystemAtlas
from perception.vision_service import VisionService

load_dotenv()

LEASE_KEY = "daemon:core_owner"
LEASE_TTL_SECONDS = 90


class AigisCoreDaemon:
    """Orquestrador leve de percepção contínua e proatividade em segundo plano."""

    def __init__(self) -> None:
        self.bus = EventBus.get_instance()
        self.storage = MemoryStorage()
        self.watcher = ActivityWatcher(storage=self.storage, bus=self.bus)
        self.atlas = SystemAtlas.get_instance()
        self.workspace_hub = WorkspaceHub()
        self.proactive_hub = ProactiveLifeHub(storage=self.storage)
        self.idle_dreamer = IdleDreamer(bus=self.bus)
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []

    async def _renew_lease_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.bus.set_state(
                    LEASE_KEY,
                    {
                        "pid": os.getpid(),
                        "updated_at": datetime.now().astimezone().isoformat(),
                    },
                    expire_seconds=LEASE_TTL_SECONDS,
                )
            except Exception as e:
                logger.debug(f"[AigisDaemon] Erro ao renovar lease Redis: {e}")
            await asyncio.sleep(30)

    async def _release_lease(self) -> None:
        try:
            client = await self.bus.get_client()
            await client.delete(f"state:{LEASE_KEY}")
        except Exception:
            pass

    async def _atlas_workspace_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.atlas.refresh_redis_atlas()
                await self.workspace_hub.update_workspace_state()
            except Exception as e:
                logger.debug(f"[AigisDaemon] Erro ao atualizar atlas/workspace: {e}")
            await asyncio.sleep(600)

    async def _proactive_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.proactive_hub.check_upcoming_reminders_and_ping()
                await self.proactive_hub.check_new_emails_and_notify()
                await self.proactive_hub.check_autonomous_initiative()
                await self.proactive_hub.check_focus_drift()
            except Exception as e:
                logger.debug(f"[AigisDaemon] Erro no ciclo proativo: {e}")
            await asyncio.sleep(60)

    async def _cognitive_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(60)
            if self._stop_event.is_set():
                break
            try:
                await process_timeline_batch()
            except Exception as e:
                logger.debug(f"[AigisDaemon] Erro no ciclo cognitivo: {e}")

    async def _idle_dream_loop(self) -> None:
        while not self._stop_event.is_set():
            await asyncio.sleep(900)
            if self._stop_event.is_set():
                break
            try:
                await self.idle_dreamer.run_daily_mood_distillation_cycle()
                await self.idle_dreamer.run_boredom_curiosity_cycle()
                await self.idle_dreamer.run_dream_self_eval_cycle()
            except Exception as e:
                logger.debug(f"[AigisDaemon] Erro no ciclo de tédio/sonho: {e}")

    async def _handle_mobile_event(self, payload: dict) -> None:
        source = str(payload.get("source") or "mobile")
        category = str(payload.get("category") or "geral")
        project = str(payload.get("project") or source)
        label = str(payload.get("label") or payload.get("note") or project)
        is_productive = bool(payload.get("is_productive", True))
        duration_seconds = int(payload.get("duration_seconds") or 0)
        await self.watcher.record_external_activity(
            source=source,
            category=category,
            project=project,
            label=label,
            is_productive=is_productive,
            duration_seconds=duration_seconds,
        )
        TemporalStateLedger.get_instance().invalidate_cache()
        logger.info(f"[AigisDaemon] Evento mobile absorvido ({source}): {label}")

    async def _handle_async_job(self, payload: dict) -> None:
        job_type = str(payload.get("type") or "").strip().lower()
        if job_type == "atlas_refresh":
            await self.atlas.refresh_redis_atlas()
            await self.workspace_hub.update_workspace_state()
        elif job_type == "cognitive_reflection":
            await process_timeline_batch()
        elif job_type == "idle_daily_mood":
            await self.idle_dreamer.run_daily_mood_distillation_cycle(
                force=bool(payload.get("force", False))
            )
        elif job_type == "idle_curiosity":
            await self.idle_dreamer.run_boredom_curiosity_cycle(force=bool(payload.get("force", False)))
        elif job_type == "idle_dream":
            await self.idle_dreamer.run_dream_self_eval_cycle(force=bool(payload.get("force", False)))
        elif job_type == "vision_analyze" and payload.get("path"):
            await VisionService.get_instance().analyze_image(
                payload["path"],
                question=payload.get("question"),
                prefer_fallback=bool(payload.get("use_fallback", False)),
            )
        else:
            logger.debug(f"[AigisDaemon] Job assíncrono ignorado/desconhecido: {job_type}")

    def request_stop(self) -> None:
        self._stop_event.set()

    async def run(self) -> None:
        from core.daemon_lock import acquire_daemon_lock

        lock_info = acquire_daemon_lock()
        await self.storage.ensure_temporal_tables()
        logger.info(
            f"[AigisDaemon] Iniciado (PID={lock_info['pid']}, commit={lock_info['commit']}, "
            f"provider={self.watcher.provider.name}, 0% GPU)."
        )

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.request_stop)
            except NotImplementedError:
                pass

        consumer_name = f"daemon-{os.getpid()}"
        stream_mobile_task = await self.bus.subscribe_stream(
            STREAM_MOBILE_EVENTS,
            group="core_daemon",
            consumer=consumer_name,
            callback=self._handle_mobile_event,
        )
        stream_jobs_task = await self.bus.subscribe_stream(
            STREAM_ASYNC_JOBS,
            group="core_daemon",
            consumer=consumer_name,
            callback=self._handle_async_job,
        )

        self._tasks = [
            asyncio.create_task(self._renew_lease_loop(), name="daemon_lease"),
            asyncio.create_task(self.watcher.run_forever(), name="activity_watcher"),
            asyncio.create_task(self._atlas_workspace_loop(), name="atlas_workspace"),
            asyncio.create_task(self._proactive_loop(), name="proactive_hub"),
            asyncio.create_task(self._cognitive_loop(), name="cognitive_worker"),
            asyncio.create_task(self._idle_dream_loop(), name="idle_dreamer"),
            stream_mobile_task,
            stream_jobs_task,
        ]

        try:
            await self._stop_event.wait()
        finally:
            logger.info("[AigisDaemon] Encerrando e persistindo sessão em aberto...")
            for task in self._tasks:
                task.cancel()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            await self.watcher.stop()
            await self._release_lease()
            await self.bus.close()
            logger.info("[AigisDaemon] Finalizado com segurança.")


async def main() -> None:
    daemon = AigisCoreDaemon()
    await daemon.run()


if __name__ == "__main__":
    asyncio.run(main())
