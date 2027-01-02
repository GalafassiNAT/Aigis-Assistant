import asyncio
import os
import re
import sys
import time
from pathlib import Path

# Garante que a raiz do projeto esteja no sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Garante suporte UTF-8 no stdout do Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import discord
from dotenv import load_dotenv
from loguru import logger

from core.bus import CH_DISCORD_EVENTS, STREAM_PROACTIVE_ALERTS, EventBus
from core.client import chat, load_system_prompt
from core.context import ContextManager, UserContext
from core.discord_hub import DiscordHub
from core.model_router import LocalModelOfflineError
from core.proactive_hub import ProactiveLifeHub
from core.timeline import INBOX_DIR, SharedSession
from memory.seed_loader import load_proactive_topics
from memory.storage import MemoryStorage
from perception.vision_service import VisionService, is_image_file

load_dotenv()

DISCORD_BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN", "")
DISCORD_OWNER_ID = os.getenv("DISCORD_OWNER_ID", "")
DEDICATED_CHANNEL_NAME = os.getenv("DISCORD_DEDICATED_CHANNEL", "test").lower()

# Tópicos que disparam intervenção proativa do bot em canais gerais (configurável via .env/seed)
PROACTIVE_TOPICS = load_proactive_topics()

# Cache de sessões por canal/DM para manter contexto recente
sessions: dict[int, ContextManager] = {}
storage = MemoryStorage()

intents = discord.Intents.default()
intents.message_content = True
intents.guilds = True
intents.reactions = True
client = discord.Client(intents=intents)
_bot_msg_turn_map: dict[int, dict[str, str]] = {}
hub = DiscordHub(client)
proactive_hub = ProactiveLifeHub()
bus = EventBus.get_instance()


def get_user_context(author: discord.User | discord.Member) -> UserContext:
    """Mapeia usuário do Discord. Identifica dono via DISCORD_OWNER_ID."""
    author_id_str = str(author.id)
    is_owner = bool(DISCORD_OWNER_ID and author_id_str == DISCORD_OWNER_ID.strip())

    return UserContext(
        user_id="local:owner" if is_owner else f"discord:{author_id_str}",
        name=author.display_name,
        is_owner=is_owner,
        platform="discord",
    )


def _hydrate_owner_context(cm: ContextManager, limit: int = 8) -> int:
    """Re-hidrata os últimos turnos do dono a partir de `shared_timeline` (continuidade pós-restart)."""
    if not cm.user.is_owner:
        return 0
    try:
        events = SharedSession.get_instance()._sync_get_recent_events(limit=limit)
    except Exception:  # noqa: BLE001
        return 0
    added = 0
    for ev in events:
        content = str(ev.get("content") or "").strip()
        if not content:
            continue
        author = str(ev.get("author") or "").lower()
        role = "assistant" if author in ("aigis", "assistant") else "user"
        cm.add_message(role, content[:1200])
        added += 1
    return added


def get_or_create_context(channel_id: int, author: discord.User | discord.Member) -> ContextManager:
    """Recupera ou instancia ContextManager por canal."""
    if channel_id not in sessions:
        user_ctx = get_user_context(author)
        cm = ContextManager(max_chars=25000, user=user_ctx)
        cm.set_system_prompt(load_system_prompt())
        if user_ctx.is_owner:
            restored = _hydrate_owner_context(cm, limit=8)
            if restored:
                logger.info(f"[DiscordBot] Re-hidratados {restored} turnos do shared_timeline (canal {channel_id}).")
        sessions[channel_id] = cm
    else:
        sessions[channel_id].user = get_user_context(author)
    return sessions[channel_id]


def _sync_log_chat(
    channel_id: str,
    channel_name: str,
    author_id: str,
    author_name: str,
    content: str,
    is_bot: bool,
):
    """Grava mensagem no PostgreSQL para futuro dataset de fine-tuning."""
    try:
        with storage._get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO chat_logs (channel_id, channel_name, author_id, author_name, content, is_bot)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (channel_id, channel_name, author_id, author_name, content, is_bot),
            )
            conn.commit()
    except Exception:
        pass


async def log_chat(
    channel_id: str,
    channel_name: str,
    author_id: str,
    author_name: str,
    content: str,
    is_bot: bool,
):
    await asyncio.to_thread(
        _sync_log_chat,
        channel_id,
        channel_name,
        author_id,
        author_name,
        content,
        is_bot,
    )


def extract_discord_embeds_block(embeds: list) -> str:
    """Extrai resumos públicos de `message.embeds` do Discord (0% GPU, sem scraping)."""
    parts: list[str] = []
    for emb in embeds or []:
        title = (getattr(emb, "title", None) or "").strip()
        desc = (getattr(emb, "description", None) or "").strip()
        url = (getattr(emb, "url", None) or "").strip()
        if not (title or desc):
            continue
        lines = []
        if title:
            lines.append(f"Título: {title}")
        if desc:
            lines.append(f"Descrição: {desc[:600]}")
        if url:
            lines.append(f"URL: {url}")
        parts.append("\n".join(lines))
    if not parts:
        return ""
    return "[Fonte: preview público Discord Embed]\n" + "\n---\n".join(parts[:3])


def should_intervene_heuristically(content: str) -> bool:
    """Heurística leve: detecta se a conversa cita projetos-chave ou termos técnicos relevantes."""
    texto = content.lower()
    for pattern in PROACTIVE_TOPICS:
        if re.search(pattern, texto):
            return True
    return False


@client.event
async def on_ready():
    print(f"🤖 Bot conectado no Discord como {client.user} (ID: {client.user.id})")
    try:
        from memory.embeddings import get_embedding

        await asyncio.to_thread(get_embedding, "warmup")
        print("⚡ Warmup de embeddings concluído!")
    except Exception as e:
        print(f"Aviso de warmup: {e}")

    # 1. Configura a estrutura de canais canônicos na categoria Botdev
    if client.guilds:
        primary_guild = client.guilds[0]
        channels = await hub.setup_channels(primary_guild, category_name="Botdev")
        print(f"📁 Canais da Aigis ativos: {list(channels.keys())}")

        # 2. Compila e publica o briefing proativo inicial no Redis
        briefing = await proactive_hub.broadcast_briefing_to_bus()
        print(f"📅 Briefing proativo sincronizado no Redis: {briefing.get('total_pending')} itens")

    # 3. Assina eventos do Redis em background para postar status e alertas automáticos
    async def _handle_proactive_event(payload: dict):
        target_adapter = payload.get("target_adapter")
        if target_adapter not in (None, "", "discord"):
            return

        ev_type = payload.get("type")
        if ev_type == "status_log":
            await hub.post_status_log(
                action=payload.get("action", "Ação"),
                description=payload.get("description", ""),
                success=payload.get("success", True),
                duration_ms=payload.get("duration_ms"),
            )
        elif ev_type == "agenda_alert":
            await hub.post_agenda_event(
                title=payload.get("title", "Compromisso"),
                time_str=payload.get("time_str", "A definir"),
                details=payload.get("details", ""),
                location=payload.get("location", ""),
                ping_owner=payload.get("ping_owner", False),
            )
        elif ev_type == "inbox_alert":
            await hub.post_inbox_email(
                sender=payload.get("sender", "Desconhecido"),
                subject=payload.get("subject", "Sem assunto"),
                summary=payload.get("summary", ""),
                date_str=payload.get("date_str", ""),
                priority=payload.get("priority", "Normal"),
                ping_owner=payload.get("ping_owner", False),
            )

        elif ev_type in ("initiative_message", "idle_curiosity_question", "proactive_intent"):
            target_channel = payload.get("channel", "aigis-feed")
            content = payload.get("content", "")
            chan = channels.get(target_channel) or channels.get(DEDICATED_CHANNEL_NAME)
            if chan and content:
                await chan.send(content)

    await bus.subscribe_stream(
        STREAM_PROACTIVE_ALERTS,
        group="discord_bot",
        consumer=f"discord-{os.getpid()}",
        callback=_handle_proactive_event,
    )

    # 4. Worker contínuo de checagem de lembretes, emails, iniciativas e desvio de foco (roda a cada 60s em background)
    async def _is_external_core_daemon_active() -> bool:
        lease = await bus.get_state("daemon:core_owner")
        return isinstance(lease, dict) and lease.get("pid") not in (None, os.getpid())

    async def _reminder_daemon():
        while True:
            try:
                if not await _is_external_core_daemon_active():
                    await proactive_hub.check_upcoming_reminders_and_ping()
                    await proactive_hub.check_new_emails_and_notify()
                    await proactive_hub.check_autonomous_initiative()
                    await proactive_hub.check_focus_drift()
            except Exception as e:
                logger.debug(f"[DiscordDaemon] Erro ao checar lembretes/emails/iniciativas: {e}")
            await asyncio.sleep(60)

    asyncio.create_task(_reminder_daemon())

    # 5. Worker cognitivo contínuo de reflexão e curadoria de datasets (a cada 60s)
    from memory.worker import process_timeline_batch

    async def _cognitive_daemon():
        while True:
            await asyncio.sleep(60)
            try:
                if not await _is_external_core_daemon_active():
                    await process_timeline_batch()
            except Exception as e:
                logger.debug(f"[CognitiveDaemon] Erro no processamento cognitivo: {e}")

    asyncio.create_task(_cognitive_daemon())


@client.event
async def on_message(message: discord.Message):
    # Ignora mensagens geradas pelo próprio bot
    if message.author == client.user:
        return

    canal_nome = getattr(message.channel, "name", "dm").lower()
    canal_id_str = str(message.channel.id)
    autor_id_str = str(message.author.id)
    has_attachments = len(message.attachments) > 0

    # 1. Logging passivo contínuo para dataset de fine-tuning
    asyncio.create_task(
        log_chat(
            channel_id=canal_id_str,
            channel_name=canal_nome,
            author_id=autor_id_str,
            author_name=message.author.display_name,
            content=message.clean_content,
            is_bot=False,
        )
    )

    # 2. Notificação em tempo real via Redis (Voz fica ciente imediatamente do que ocorre no Discord)
    asyncio.create_task(
        bus.publish(
            CH_DISCORD_EVENTS,
            {
                "author": message.author.display_name,
                "author_id": autor_id_str,
                "channel": canal_nome,
                "channel_id": canal_id_str,
                "content": message.clean_content,
                "has_attachments": has_attachments,
                "is_owner": bool(DISCORD_OWNER_ID and autor_id_str == str(DISCORD_OWNER_ID).strip()),
            },
        )
    )

    # 3. Critérios de ativação de resposta
    is_dm = isinstance(message.channel, discord.DMChannel)
    is_dedicated = canal_nome in (
        DEDICATED_CHANNEL_NAME,
        "aigis-feed",
        "aigis-inbox",
        "aigis-agenda",
    )
    is_mentioned = client.user in message.mentions
    is_heuristic = should_intervene_heuristically(message.clean_content)

    # Se não for DM, canal dedicado, menção direta ou trigger heurístico (ou anexo relevante), ignora
    if not (is_dm or is_dedicated or is_mentioned or is_heuristic or has_attachments):
        return

    # Limpa menção antes de processar anexos para passar a legenda ao módulo de visão
    clean_caption = message.clean_content.replace(f"@{client.user.name}", "").strip()

    # Processa anexos se houver
    anexos_desc = []
    anexos_meta = []
    if message.attachments:
        vision_service = VisionService.get_instance()
        for att in message.attachments:
            safe_name = f"{int(time.time())}_{att.filename}"
            caminho_local = INBOX_DIR / safe_name
            try:
                await att.save(str(caminho_local))
                tamanho_kb = att.size / 1024
                snippet = ""
                meta_item = {
                    "filename": att.filename,
                    "file_path": str(caminho_local),
                    "size": att.size,
                }

                if is_image_file(att.filename, att.content_type):
                    vision_res = await vision_service.analyze_image(
                        caminho_local,
                        question=clean_caption or None,
                    )
                    snippet = f"\n{vision_res.to_prompt_block()}"
                    meta_item["engine_used"] = vision_res.engine_used
                    meta_item["ocr_chars"] = len(vision_res.ocr_text or "")
                elif att.content_type and any(
                    t in att.content_type for t in ["text", "json", "python", "javascript", "csv"]
                ):
                    try:
                        conteudo_prev = caminho_local.read_text(encoding="utf-8", errors="replace")[
                            :1000
                        ]
                        snippet = f"\nConteúdo prévio:\n```{conteudo_prev}```"
                    except Exception:
                        pass

                anexos_desc.append(
                    f"- Anexo: {att.filename} ({tamanho_kb:.1f} KB) salvo em `{caminho_local}`{snippet}"
                )
                anexos_meta.append(meta_item)
            except Exception as e:
                anexos_desc.append(f"- Anexo {att.filename}: Falha ao salvar ({e})")

    raw_embeds = list(getattr(message, "embeds", []) or [])
    if not raw_embeds and re.search(r"https?://", clean_caption):
        # Discord gera embeds de link de forma assíncrona ~0.3–1.5s após `on_message`
        try:
            await asyncio.sleep(1.2)
            refreshed = await message.channel.fetch_message(message.id)
            raw_embeds = list(getattr(refreshed, "embeds", []) or [])
        except Exception:  # noqa: BLE001
            pass

    embed_block = extract_discord_embeds_block(raw_embeds)
    conteudo = clean_caption
    if embed_block:
        conteudo = (conteudo + "\n\n" if conteudo else "") + embed_block
    if anexos_desc:
        conteudo = (conteudo + "\n" if conteudo else "") + "\n".join(anexos_desc)

    if not conteudo:
        return

    user_ctx = get_user_context(message.author)
    shared_session = SharedSession.get_instance()

    # Se for o dono do sistema, integra diretamente na Sessão Unificada (Voz + PC + Discord)
    if user_ctx.is_owner:
        await shared_session.add_user_message(
            source="discord",
            content=conteudo,
            metadata={"attachments": anexos_meta, "channel": canal_nome},
        )
        context = shared_session.context
    else:
        context = get_or_create_context(message.channel.id, message.author)
        context.add_message("user", conteudo)

    async with message.channel.typing():
        resposta_tokens = []
        sent_message = None
        last_edit_time = 0.0
        chunk_offset = 0
        tools_executed = []

        try:
            async for token in chat(
                context.get_messages(),
                user_id=context.user.user_id,
                executed_tools_collector=tools_executed,
            ):
                resposta_tokens.append(token)
                agora = asyncio.get_event_loop().time()

                current_text = "".join(resposta_tokens)
                visible = current_text[chunk_offset:]
                if not sent_message and visible.strip():
                    initial = visible[:1900]
                    sent_message = await message.reply(initial + " ▌")
                    last_edit_time = agora
                elif sent_message and len(visible) > 1900:
                    # Fecha a mensagem atual e abre um novo bloco em tempo real (evita 400 silencioso > 2000 chars)
                    await sent_message.edit(content=visible[:1900])
                    chunk_offset += 1900
                    tail = current_text[chunk_offset:]
                    sent_message = await message.channel.send((tail[:1900] or "...") + " ▌")
                    last_edit_time = agora
                elif sent_message and (agora - last_edit_time) > 1.2:
                    try:
                        await sent_message.edit(content=visible + " ▌")
                        last_edit_time = agora
                    except Exception:
                        pass
        except LocalModelOfflineError as e:
            await message.reply(f"⚠️ {e}")
            return

        resposta_completa = "".join(resposta_tokens).strip()
        reaction_emojis = re.findall(r"\[\[REACT:([^\]]{1,12})\]\]", resposta_completa)
        resposta_completa = re.sub(r"\[\[REACT:[^\]]{1,12}\]\]", "", resposta_completa).strip()
        for em in dict.fromkeys(e.strip() for e in reaction_emojis if e.strip()):
            try:
                await message.add_reaction(em)
            except Exception:  # noqa: BLE001
                pass

        resposta_completa = re.sub(
            r"`(?:create_calendar_event|read_email_body|create_file|delete_file|execute_command|analyze_image|inspect_screen|inspect_machine_state|inspect_directory_tree|search_codebase|manage_task_ledger|get_activity_report)\([^`]*\)`",
            "",
            resposta_completa,
        ).strip()
        # Se a resposta foi apenas reação espontânea por emoji, evita enviar texto redundante
        if reaction_emojis and not resposta_completa and not tools_executed:
            if sent_message:
                try:
                    await sent_message.delete()
                except Exception:  # noqa: BLE001
                    pass
            return
        if not resposta_completa:
            resposta_completa = "Não obtive resposta do modelo."

        context.add_message("assistant", resposta_completa)
        if user_ctx.is_owner:
            meta = {"grounded": bool(tools_executed)}
            if tools_executed:
                meta["tool_calls"] = [item["tool_call"] for item in tools_executed]
                meta["tool_results"] = [item["result"] for item in tools_executed]
            await shared_session.add_assistant_message(resposta_completa, metadata=meta)
            await shared_session.notify_voice(
                resposta_completa[:200] if len(resposta_completa) > 200 else resposta_completa,
                lang="pt",
            )

        # Grava resposta do bot no dataset
        asyncio.create_task(
            log_chat(
                channel_id=canal_id_str,
                channel_name=canal_nome,
                author_id=str(client.user.id),
                author_name=client.user.name,
                content=resposta_completa,
                is_bot=True,
            )
        )

        tool_names = list(
            dict.fromkeys(
                str(item.get("tool_call", {}).get("function", {}).get("name") or "")
                for item in tools_executed
            )
        )
        tool_names = [n for n in tool_names if n]
        footer = f"\n\n-# 🛠️ {', '.join(tool_names)}" if tool_names else ""
        display_text = resposta_completa + footer

        target_msg = sent_message
        remaining_text = display_text[chunk_offset:] if sent_message else display_text
        if sent_message:
            if len(remaining_text) <= 2000:
                await sent_message.edit(content=remaining_text or display_text[-1900:])
            else:
                await sent_message.edit(content=remaining_text[:1950])
                for chunk in [
                    remaining_text[i : i + 1950]
                    for i in range(1950, len(remaining_text), 1950)
                ]:
                    target_msg = await message.channel.send(chunk)
        else:
            if len(remaining_text) <= 2000:
                target_msg = await message.reply(remaining_text)
            else:
                for chunk in [
                    remaining_text[i : i + 1950] for i in range(0, len(remaining_text), 1950)
                ]:
                    target_msg = await message.channel.send(chunk)

        if target_msg is not None and resposta_completa.strip():
            if len(_bot_msg_turn_map) >= 200:
                _bot_msg_turn_map.pop(next(iter(_bot_msg_turn_map)))
            _bot_msg_turn_map[target_msg.id] = {
                "prompt": message.content or "",
                "response": resposta_completa,
                "channel": getattr(message.channel, "name", "") or "",
            }


@client.event
async def on_raw_reaction_add(payload: discord.RawReactionActionEvent):
    """Coleta feedback humano rápido (`👍`/`👎`) do dono em `data/training/real_feedback.jsonl`."""
    if client.user and payload.user_id == client.user.id:
        return
    if DISCORD_OWNER_ID and str(payload.user_id) != DISCORD_OWNER_ID.strip():
        return
    emoji = str(payload.emoji)
    label = "positive" if emoji == "👍" else ("negative" if emoji == "👎" else "")
    if not label:
        return
    turn = _bot_msg_turn_map.get(payload.message_id)
    if not turn:
        return
    from memory.feedback_store import record_reaction_feedback

    record_reaction_feedback(
        label=label,
        prompt=turn["prompt"],
        response=turn["response"],
        message_id=payload.message_id,
        channel=turn["channel"],
    )


def run_bot():
    if not DISCORD_BOT_TOKEN:
        print("❌ Erro: DISCORD_BOT_TOKEN não configurado no .env")
        return
    client.run(DISCORD_BOT_TOKEN)


if __name__ == "__main__":
    run_bot()
