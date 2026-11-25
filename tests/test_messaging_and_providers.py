"""Testes para Mensageria Durável (Redis Streams + XACK + DLQ) e WindowFocusProviders multiplataforma."""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.bus import (  # noqa: E402
    CH_PROACTIVE_ALERTS,
    STREAM_DEAD_LETTER,
    STREAM_PROACTIVE_ALERTS,
    EventBus,
)
from perception.activity_watcher import ActivityWatcher  # noqa: E402
from perception.window_providers import (  # noqa: E402
    FallbackNullProvider,
    HyprlandWindowProvider,
    SwayWindowProvider,
    WindowFocusProvider,
    WindowInfo,
    WindowsWindowProvider,
    X11WindowProvider,
    detect_window_provider,
)


def test_redis_stream_offline_durability_and_xack():
    """Mensagens enfileiradas enquanto consumidor está offline devem ser entregues com XACK."""

    async def _run():
        bus = EventBus()
        stream = f"stream:test_offline_{int(time.time() * 1000)}"
        group = "test_grp"
        received: list[dict[str, Any]] = []
        client = await bus.get_client()

        try:
            # 1. Produtor envia antes do consumidor existir (simula Discord Bot offline)
            id1 = await bus.enqueue_stream(stream, {"type": "agenda_alert", "seq": 1})
            id2 = await bus.enqueue_stream(stream, {"type": "inbox_alert", "seq": 2})
            assert id1 and id2

            # 2. Consumidor inicia depois e drena tudo
            async def _cb(payload: dict[str, Any]) -> None:
                received.append(payload)

            count = await bus.consume_stream_once(
                stream=stream,
                group=group,
                consumer="worker-1",
                callback=_cb,
                count=10,
                block_ms=100,
                reclaim_pending=False,
            )
            assert count == 2
            assert [r["seq"] for r in received] == [1, 2]

            # 3. Confirma 0 pendentes após XACK
            pending = await client.xpending(stream, group)
            assert pending["pending"] == 0
        finally:
            await client.delete(stream)
            await bus.close()

    asyncio.run(_run())


def test_redis_stream_retries_and_dead_letter_queue():
    """Mensagens que falham repetidamente devem ser retentadas e movidas para DLQ."""

    async def _run():
        bus = EventBus()
        stream = f"stream:test_dlq_{int(time.time() * 1000)}"
        group = "dlq_grp"
        attempts = 0
        client = await bus.get_client()
        dlq_ids_before = {
            mid for mid, _ in await client.xrange(STREAM_DEAD_LETTER, count=100)
        }

        try:
            await bus.enqueue_stream(stream, {"marker": stream, "bad": True})

            async def _always_fail(_payload: dict[str, Any]) -> None:
                nonlocal attempts
                attempts += 1
                raise RuntimeError("falha simulada de entrega")

            # max_retries=2 -> 1ª tentativa reenfileira (retry=1), 2ª tentativa move para DLQ
            await bus.consume_stream_once(
                stream, group, "c1", _always_fail, count=5, block_ms=50, max_retries=2, reclaim_pending=False
            )
            await bus.consume_stream_once(
                stream, group, "c1", _always_fail, count=5, block_ms=50, max_retries=2, reclaim_pending=False
            )
            assert attempts == 2

            dlq_entries = await client.xrange(STREAM_DEAD_LETTER, count=100)
            new_dlq = [
                (mid, fields)
                for mid, fields in dlq_entries
                if mid not in dlq_ids_before and fields.get("original_stream") == stream
            ]
            assert len(new_dlq) == 1
            assert "falha simulada" in new_dlq[0][1]["error"]
            assert new_dlq[0][1]["retries"] == "2"

            # Limpa entrada de teste da DLQ
            for mid, _ in new_dlq:
                await client.xdel(STREAM_DEAD_LETTER, mid)
        finally:
            await client.delete(stream)
            await bus.close()

    asyncio.run(_run())


def test_publish_proactive_alert_dual_delivery(monkeypatch: pytest.MonkeyPatch):
    bus = EventBus()
    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def _mock_enqueue(stream: str, payload: dict[str, Any], maxlen: int = 1000, retries: int = 0):
        calls.append(("stream", stream, payload))
        return "1-0"

    async def _mock_publish(channel: str, payload: dict[str, Any]):
        calls.append(("pubsub", channel, payload))
        return 1

    monkeypatch.setattr(bus, "enqueue_stream", _mock_enqueue)
    monkeypatch.setattr(bus, "publish", _mock_publish)

    msg_id = asyncio.run(bus.publish_proactive_alert({"type": "agenda_alert", "title": "Teste"}))
    assert msg_id == "1-0"
    assert calls[0][0] == "stream" and calls[0][1] == STREAM_PROACTIVE_ALERTS
    assert calls[1][0] == "pubsub" and calls[1][1] == CH_PROACTIVE_ALERTS


def test_window_focus_provider_selection_and_decoupled_watcher():
    assert isinstance(detect_window_provider("hyprland"), HyprlandWindowProvider)
    assert isinstance(detect_window_provider("sway"), SwayWindowProvider)
    assert isinstance(detect_window_provider("x11"), X11WindowProvider)
    assert isinstance(detect_window_provider("windows"), WindowsWindowProvider)
    assert isinstance(detect_window_provider("none"), FallbackNullProvider)

    # Autodetecção no ambiente atual (Arch Linux + Hyprland)
    auto_prov = detect_window_provider("auto")
    assert auto_prov.name in ("hyprland", "sway", "x11", "windows", "none")

    # Testa ActivityWatcher completamente desacoplado usando um provider fake em memória
    class _FakeProvider(WindowFocusProvider):
        name = "fake_os"

        def is_available(self) -> bool:
            return True

        async def get_active_window(self) -> WindowInfo | None:
            return WindowInfo(app_class="code", window_title="bus.py — Aigis-Assistant", workspace="1")

        async def stream_events(
            self,
            on_change: Callable[[WindowInfo], Awaitable[None]],
            stop_event: asyncio.Event,
        ) -> None:
            await on_change(
                WindowInfo(app_class="obsidian", window_title="Sistemas Distribuídos", workspace="2")
            )
            stop_event.set()

    class _MemBus:
        def __init__(self):
            self.states: dict[str, Any] = {}

        async def set_state(self, key: str, value: Any, expire_seconds: int | None = None):
            self.states[key] = value
            return True

        async def publish(self, channel: str, payload: dict[str, Any]):
            return 1

    class _MemStorage:
        async def ensure_temporal_tables(self):
            return None

        async def add_activity_session(self, **kwargs):
            return 1

    async def _run_decoupled():
        mem_bus = _MemBus()
        watcher = ActivityWatcher(
            storage=_MemStorage(),
            bus=mem_bus,
            provider=_FakeProvider(),
            min_session_seconds=15,
        )
        await watcher.run_forever()
        assert watcher.provider.name == "fake_os"
        assert mem_bus.states["current_activity"]["category"] == "estudo"
        assert "Sistemas" in mem_bus.states["current_activity"]["project"]

    asyncio.run(_run_decoupled())
