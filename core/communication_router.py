"""Roteador de Comunicação Desacoplado (Content-Based Router + Channel Adapters).

Desacopla produtores proativos (`IdleDreamer`, `ProactiveLifeHub`, etc.) dos meios
de entrega concretos (Voz, Discord, CLI, Mobile). Produtores emitem `ProactiveIntent`
agnóstica de canal e o `CommunicationRouter` decide o adaptador de destino com base
na presença ativa no Redis (`state:active_channel`) e na modalidade do conteúdo.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from core.bus import EventBus

ACTIVE_CHANNEL_KEY = "active_channel"
VOICE_QUEUE_KEY = "voice_pending_intents"
VOICE_QUEUE_MAX_ITEMS = 5
VOICE_QUEUE_TTL_SECONDS = 1800

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)


@dataclass
class ProactiveIntent:
    """Intenção proativa agnóstica de canal emitida por módulos cognitivos."""

    intent_type: str
    text: str
    modality: str = "auto"  # "spoken_ok" | "rich_media" | "auto"
    topic: str = "general"
    urgency: str = "low"
    urls: list[str] = field(default_factory=list)
    fallback_channel: str = "aigis-feed"
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_modality(intent: ProactiveIntent) -> str:
    """Classifica se a intenção é adequada para fala natural (`spoken_ok`) ou requer mídia visual (`rich_media`)."""
    explicit = (intent.modality or "auto").strip().lower()
    if explicit in ("spoken_ok", "rich_media"):
        return explicit

    text = intent.text or ""
    if intent.urls or _URL_RE.search(text) or "```" in text or len(text) > 400:
        return "rich_media"
    return "spoken_ok"


class CommunicationRouter:
    """Roteia `ProactiveIntent` para Voz (fila não-intrusiva) ou Discord sem acoplamento no produtor."""

    _instance: "CommunicationRouter | None" = None

    def __init__(self, bus: EventBus | None = None) -> None:
        self.bus = bus or EventBus.get_instance()

    @classmethod
    def get_instance(cls) -> "CommunicationRouter":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    async def set_active_channel(self, channel: str, ttl_seconds: int = 180) -> None:
        """Atualiza o canal ativo recente no Redis (`voice` | `discord` | `cli`)."""
        try:
            await self.bus.set_state(
                ACTIVE_CHANNEL_KEY,
                {
                    "channel": (channel or "discord").strip().lower(),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                expire_seconds=ttl_seconds,
            )
        except Exception as e:
            logger.debug(f"[CommRouter] Falha ao registrar canal ativo: {e}")

    async def get_active_channel(self) -> str:
        """Consulta o canal onde a usuária esteve ativa mais recentemente (padrão: `discord`)."""
        try:
            state = await self.bus.get_state(ACTIVE_CHANNEL_KEY)
            if isinstance(state, dict) and state.get("channel"):
                return str(state["channel"]).strip().lower()
        except Exception:
            pass
        return "discord"

    @staticmethod
    def decide_adapter(intent: ProactiveIntent, active_channel: str) -> str:
        """Regra de roteamento: Voz só recebe `spoken_ok` quando a usuária está em voz; links/texto longo vão ao Discord."""
        resolved = resolve_modality(intent)
        if (active_channel or "").strip().lower() == "voice" and resolved == "spoken_ok":
            return "voice"
        return "discord"

    async def enqueue_voice_pause_queue(self, intent: ProactiveIntent) -> None:
        """Enfileira fala proativa em fila não-intrusiva (nunca faz barge-in durante fala ativa)."""
        try:
            existing = await self.bus.get_state(VOICE_QUEUE_KEY)
            items: list[dict[str, Any]] = []
            if isinstance(existing, dict) and isinstance(existing.get("items"), list):
                items = list(existing["items"])

            items.append(
                {
                    "intent_type": intent.intent_type,
                    "text": intent.text,
                    "topic": intent.topic,
                    "urgency": intent.urgency,
                    "queued_at": datetime.now(timezone.utc).isoformat(),
                    "metadata": intent.metadata,
                }
            )
            items = items[-VOICE_QUEUE_MAX_ITEMS:]
            await self.bus.set_state(
                VOICE_QUEUE_KEY,
                {"items": items},
                expire_seconds=VOICE_QUEUE_TTL_SECONDS,
            )
        except Exception as e:
            logger.debug(f"[CommRouter] Falha ao enfileirar intenção de voz: {e}")

    async def pop_voice_pause_queue(self) -> dict[str, Any] | None:
        """Retira a próxima intenção aguardando pausa natural no adaptador de voz."""
        try:
            existing = await self.bus.get_state(VOICE_QUEUE_KEY)
            if not isinstance(existing, dict) or not existing.get("items"):
                return None
            items = list(existing["items"])
            head = items.pop(0)
            await self.bus.set_state(
                VOICE_QUEUE_KEY,
                {"items": items},
                expire_seconds=VOICE_QUEUE_TTL_SECONDS,
            )
            return head
        except Exception:
            return None

    async def dispatch(self, intent: ProactiveIntent) -> dict[str, Any]:
        """Resolve modalidade + adaptador alvo e despacha pelo barramento durável."""
        resolved_modality = resolve_modality(intent)
        active_channel = await self.get_active_channel()
        target_adapter = self.decide_adapter(intent, active_channel=active_channel)

        if target_adapter == "voice":
            await self.enqueue_voice_pause_queue(intent)

        payload: dict[str, Any] = {
            "type": intent.intent_type,
            "target_adapter": target_adapter,
            "channel": intent.fallback_channel,
            "content": intent.text,
            "modality": resolved_modality,
            "topic": intent.topic,
            "urgency": intent.urgency,
            "urls": list(intent.urls),
            "metadata": dict(intent.metadata),
            "intent": asdict(intent),
        }
        await self.bus.publish_proactive_alert(payload)
        return payload
