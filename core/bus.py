"""
Barramento Híbrido de Mensageria e Estado Efêmero da Aigis (Redis 7: Pub/Sub + Streams).

Separa duas semânticas de entrega sobre o mesmo Redis (0 MB extras de infraestrutura):
1. Pub/Sub Efêmero (*at-most-once*): presença em tempo real, troca de janela, voz, Live2D.
2. Redis Streams Duráveis (*at-least-once* com Consumer Groups, XACK, XAUTOCLAIM e DLQ):
   - `stream:proactive_alerts`: alertas de agenda, Gmail e foco com recuperação offline.
   - `stream:jobs`: fila assíncrona resiliente de tarefas em segundo plano.
   - `stream:mobile_events`: eventos/contexto vindos do celular (Tailscale).
   - `stream:dead_letter`: mensagens que excederam o limite de retentativas.
"""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime
from typing import Any, Callable, Coroutine

import redis.asyncio as aioredis
from loguru import logger
from redis.exceptions import ResponseError

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Canais Pub/Sub efêmeros (baixa latência, descartáveis)
CH_DISCORD_EVENTS = "aigis:discord"      # Mensagens, anexos e comandos vindos do Discord
CH_VOICE_EVENTS = "aigis:voice"          # Transcrições de voz, falas e comandos do microfone
CH_PROACTIVE_ALERTS = "aigis:proactive"  # Espelho efêmero para ouvintes em tempo real (voz/UI)
CH_PRESENCE_STATE = "aigis:state"        # Estado de presença (falando, ouvindo, ocioso, foco)

# Streams duráveis (store-and-forward com Consumer Groups + XACK + DLQ)
STREAM_PROACTIVE_ALERTS = "stream:proactive_alerts"
STREAM_ASYNC_JOBS = "stream:jobs"
STREAM_MOBILE_EVENTS = "stream:mobile_events"
STREAM_DEAD_LETTER = "stream:dead_letter"


class EventBus:
    _instance: "EventBus | None" = None

    def __init__(self, redis_url: str = REDIS_URL):
        self.redis_url = redis_url
        self._client: aioredis.Redis | None = None
        self._subscriber_tasks: list[asyncio.Task] = []
        self._running = True

    @classmethod
    def get_instance(cls) -> "EventBus":
        if cls._instance is None:
            cls._instance = EventBus()
        return cls._instance

    async def get_client(self) -> aioredis.Redis:
        if self._client is None:
            self._client = aioredis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_timeout=5.0,
                retry_on_timeout=True,
            )
        return self._client

    # =========================================================================
    # 1. Pub/Sub Efêmero (Tempo Real, At-Most-Once)
    # =========================================================================

    async def publish(self, channel: str, payload: dict[str, Any]) -> int:
        """Publica um evento JSON em um canal Redis Pub/Sub de forma não bloqueante."""
        try:
            client = await self.get_client()
            raw_data = json.dumps(payload, ensure_ascii=False)
            return await client.publish(channel, raw_data)
        except Exception as e:
            logger.warning(f"[EventBus] Falha ao publicar em {channel}: {e}")
            return 0

    async def subscribe(
        self,
        channel: str,
        callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None] | None],
    ) -> asyncio.Task:
        """Escuta um canal Redis Pub/Sub em background e repassa mensagens ao callback."""

        async def _listen_loop():
            sub_client = aioredis.from_url(self.redis_url, decode_responses=True)
            pubsub = sub_client.pubsub()
            await pubsub.subscribe(channel)
            try:
                while self._running:
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if msg and msg.get("type") == "message":
                        try:
                            data = json.loads(msg["data"])
                            res = callback(data)
                            if asyncio.iscoroutine(res):
                                await res
                        except Exception as e:
                            logger.error(f"[EventBus] Erro ao processar mensagem em {channel}: {e}")
                    await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                pass
            finally:
                try:
                    await pubsub.unsubscribe(channel)
                    await pubsub.aclose()
                    await sub_client.aclose()
                except Exception:
                    pass

        task = asyncio.create_task(_listen_loop())
        self._subscriber_tasks.append(task)
        return task

    # =========================================================================
    # 2. Redis Streams Duráveis (At-Least-Once, Consumer Groups, XACK, DLQ)
    # =========================================================================

    async def enqueue_stream(
        self,
        stream: str,
        payload: dict[str, Any],
        maxlen: int = 1000,
        retries: int = 0,
    ) -> str | None:
        """Enfileira um evento durável em um Redis Stream com limite aproximado (`MAXLEN ~`)."""
        try:
            client = await self.get_client()
            fields = {
                "payload": json.dumps(payload, ensure_ascii=False),
                "enqueued_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "retries": str(int(retries)),
            }
            msg_id = await client.xadd(stream, fields, maxlen=maxlen, approximate=True)
            return str(msg_id)
        except Exception as e:
            logger.warning(f"[EventBus] Falha ao enfileirar em {stream}: {e}")
            return None

    async def publish_proactive_alert(self, payload: dict[str, Any]) -> str | None:
        """Entrega dupla: persiste em `STREAM_PROACTIVE_ALERTS` e espelha em `CH_PROACTIVE_ALERTS`."""
        msg_id = await self.enqueue_stream(STREAM_PROACTIVE_ALERTS, payload)
        await self.publish(CH_PROACTIVE_ALERTS, payload)
        return msg_id

    async def ensure_consumer_group(self, stream: str, group: str, start_id: str = "0") -> None:
        """Garante idempotentemente a existência do Consumer Group e do stream (`MKSTREAM`)."""
        client = await self.get_client()
        try:
            await client.xgroup_create(name=stream, groupname=group, id=start_id, mkstream=True)
        except ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def _dispatch_stream_entry(
        self,
        client: aioredis.Redis,
        stream: str,
        group: str,
        msg_id: str,
        fields: dict[str, Any],
        callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None] | None],
        max_retries: int,
    ) -> bool:
        raw_payload = fields.get("payload", "{}")
        retries = int(fields.get("retries", "0") or 0)
        try:
            data = json.loads(raw_payload) if isinstance(raw_payload, str) else raw_payload
        except Exception:
            data = {"raw": raw_payload}

        try:
            res = callback(data)
            if asyncio.iscoroutine(res):
                await res
            await client.xack(stream, group, msg_id)
            return True
        except Exception as exc:
            next_retry = retries + 1
            if next_retry >= max(1, int(max_retries)):
                logger.warning(
                    f"[EventBus] Mensagem {msg_id} de '{stream}' movida para DLQ após {next_retry} tentativas: {exc}"
                )
                await client.xadd(
                    STREAM_DEAD_LETTER,
                    {
                        "original_stream": stream,
                        "original_id": msg_id,
                        "payload": raw_payload if isinstance(raw_payload, str) else json.dumps(data, ensure_ascii=False),
                        "error": str(exc)[:500],
                        "retries": str(next_retry),
                        "failed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    },
                    maxlen=500,
                    approximate=True,
                )
            else:
                logger.debug(
                    f"[EventBus] Reenfileirando {msg_id} de '{stream}' (tentativa {next_retry}/{max_retries}): {exc}"
                )
                await client.xadd(
                    stream,
                    {
                        "payload": raw_payload if isinstance(raw_payload, str) else json.dumps(data, ensure_ascii=False),
                        "enqueued_at": fields.get(
                            "enqueued_at", datetime.now().astimezone().isoformat(timespec="seconds")
                        ),
                        "retries": str(next_retry),
                    },
                    maxlen=1000,
                    approximate=True,
                )
            await client.xack(stream, group, msg_id)
            return False

    async def consume_stream_once(
        self,
        stream: str,
        group: str,
        consumer: str,
        callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None] | None],
        count: int = 10,
        block_ms: int = 1000,
        max_retries: int = 3,
        reclaim_pending: bool = True,
        claim_min_idle_ms: int = 30000,
    ) -> int:
        """Consome até `count` entradas de um stream (incluindo recuperação de pendentes via XAUTOCLAIM)."""
        client = await self.get_client()
        await self.ensure_consumer_group(stream, group)

        processed = 0

        if reclaim_pending:
            try:
                claimed = await client.xautoclaim(
                    name=stream,
                    groupname=group,
                    consumername=consumer,
                    min_idle_time=claim_min_idle_ms,
                    start_id="0-0",
                    count=count,
                )
                claimed_entries = claimed[1] if isinstance(claimed, (list, tuple)) and len(claimed) > 1 else []
                for msg_id, fields in claimed_entries:
                    if fields:
                        await self._dispatch_stream_entry(
                            client, stream, group, msg_id, fields, callback, max_retries
                        )
                        processed += 1
            except Exception as e:
                logger.debug(f"[EventBus] XAUTOCLAIM ignorado em {stream}: {e}")

        entries = await client.xreadgroup(
            groupname=group,
            consumername=consumer,
            streams={stream: ">"},
            count=count,
            block=block_ms,
        )
        if not entries:
            return processed

        for _stream_name, msgs in entries:
            for msg_id, fields in msgs:
                await self._dispatch_stream_entry(
                    client, stream, group, msg_id, fields, callback, max_retries
                )
                processed += 1

        return processed

    async def subscribe_stream(
        self,
        stream: str,
        group: str,
        consumer: str,
        callback: Callable[[dict[str, Any]], Coroutine[Any, Any, None] | None],
        count: int = 10,
        block_ms: int = 1000,
        max_retries: int = 3,
        claim_min_idle_ms: int = 30000,
    ) -> asyncio.Task:
        """Inicia consumidor contínuo de Redis Stream em background com `XACK` e recuperação automática."""
        await self.ensure_consumer_group(stream, group)

        async def _stream_loop():
            reclaim_tick = 0
            try:
                while self._running:
                    try:
                        await self.consume_stream_once(
                            stream=stream,
                            group=group,
                            consumer=consumer,
                            callback=callback,
                            count=count,
                            block_ms=block_ms,
                            max_retries=max_retries,
                            reclaim_pending=(reclaim_tick % 10 == 0),
                            claim_min_idle_ms=claim_min_idle_ms,
                        )
                        reclaim_tick += 1
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:
                        logger.debug(f"[EventBus] Erro no consumidor de stream {stream}: {e}")
                        await asyncio.sleep(2.0)
            except asyncio.CancelledError:
                pass

        task = asyncio.create_task(_stream_loop(), name=f"stream:{stream}:{group}")
        self._subscriber_tasks.append(task)
        return task

    # =========================================================================
    # 3. Estado Efêmero Chave-Valor
    # =========================================================================

    async def set_state(self, key: str, value: Any, expire_seconds: int | None = None) -> bool:
        """Armazena um estado efêmero no Redis."""
        try:
            client = await self.get_client()
            val_str = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
            await client.set(f"state:{key}", val_str, ex=expire_seconds)
            return True
        except Exception as e:
            logger.warning(f"[EventBus] Falha ao salvar estado {key}: {e}")
            return False

    async def get_state(self, key: str) -> Any:
        """Recupera um estado efêmero do Redis."""
        try:
            client = await self.get_client()
            raw = await client.get(f"state:{key}")
            if raw is None:
                return None
            try:
                return json.loads(raw)
            except Exception:
                return raw
        except Exception as e:
            logger.warning(f"[EventBus] Falha ao recuperar estado {key}: {e}")
            return None

    async def close(self):
        """Encerra conexões e listeners do barramento."""
        self._running = False
        for t in self._subscriber_tasks:
            t.cancel()
        if self._subscriber_tasks:
            await asyncio.gather(*self._subscriber_tasks, return_exceptions=True)
            self._subscriber_tasks.clear()
        if self._client:
            await self._client.aclose()
            self._client = None
