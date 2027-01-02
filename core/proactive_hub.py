"""
Motor de Vida e Proatividade da Aigis (Estilo Toki / Companheira de Vida).
Responsável por:
1. Varrer o Obsidian Vault (Atividades e Provas, Daily Notes, Calendários) para compilar sua rotina.
2. Integrar com Google Calendar e Gmail para capturar compromissos e triagem inteligente de emails.
3. Notificar em tempo real através do barramento Redis (EventBus) e postar cards ricos no DiscordHub.
4. Alimentar o contexto de voz para saudações matinais e conversação orgânica.
"""

import asyncio
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from loguru import logger

from core.bus import CH_PROACTIVE_ALERTS, EventBus
from memory.storage import MemoryStorage

load_dotenv()

_raw_vault = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
VAULT_DIR: Path | None = Path(_raw_vault).expanduser() if _raw_vault else None


NOTIFIED_EMAILS_FILE = Path("data/notified_emails.json")

AUTOMATED_SENDER_PATTERNS = [
    r"no[-_]?reply",
    r"donotreply",
    r"do-not-reply",
    r"nao[-_]?responda",
    r"notification",
    r"notificac",
    r"newsletter",
    r"news@",
    r"boletim",
    r"digest",
    r"updates@",
    r"replies@",
    r"jobalerts",
    r"jobs-noreply",
    r"mailer[-_]?daemon",
    r"googlecommunityteam",
    r"googledev",
    r"accounts\.google\.com",
    r"mailer\.udemy",
    r"mail\.c6bank",
    r"oracle-mail",
    r"uber\.com",
    r"linkedin\.com",
    r"bounce",
]


class ProactiveLifeHub:
    def __init__(
        self,
        vault_path: Path | None = VAULT_DIR,
        storage: MemoryStorage | None = None,
        habits_path: Path | None = None,
    ):
        self.vault_path = vault_path
        self.bus = EventBus.get_instance()
        self.storage = storage or MemoryStorage()
        self.habits_path = Path(habits_path) if habits_path is not None else None

    def _load_notified_emails(self) -> set[str]:
        if NOTIFIED_EMAILS_FILE.exists():
            try:
                data = json.loads(NOTIFIED_EMAILS_FILE.read_text(encoding="utf-8"))
                return set(data)
            except Exception:
                pass
        return set()

    def _save_notified_email(self, email_id: str):
        try:
            current = self._load_notified_emails()
            current.add(email_id)
            NOTIFIED_EMAILS_FILE.parent.mkdir(parents=True, exist_ok=True)
            NOTIFIED_EMAILS_FILE.write_text(json.dumps(list(current)), encoding="utf-8")
        except Exception as e:
            logger.warning(f"[ProactiveHub] Erro ao salvar notified_email: {e}")

    # =========================================================================
    # 1. Scanner Local do Obsidian Vault
    # =========================================================================

    def scan_obsidian_tasks_and_exams(self) -> list[dict[str, Any]]:
        """Extrai tarefas pendentes e provas do Kanban e notas do Vault."""
        items: list[dict[str, Any]] = []
        if not self.vault_path or not self.vault_path.exists():
            return items

        # A) Atividades e Provas.md (Kanban)
        atividades_file = self.vault_path / "Atividades e Provas.md"
        if atividades_file.exists():
            try:
                content = atividades_file.read_text(encoding="utf-8")
                matches = re.finditer(
                    r"- \[([ xX])\] (?:\[\[(.*?)\]\]|(.*?))(?:\n|\Z)(.*?)(?=\n- \[|\Z|%%)",
                    content,
                    re.DOTALL,
                )
                for m in matches:
                    done = m.group(1).lower() == "x"
                    title = (m.group(2) or m.group(3) or "").strip()
                    extra = (m.group(4) or "").strip()

                    # Procura data e sala nos detalhes
                    date_m = re.search(r"Data:\s*([^\n\r]+)", extra, re.IGNORECASE)
                    sala_m = re.search(r"Sala:\s*([^\n\r]+)", extra, re.IGNORECASE)

                    date_str = date_m.group(1).strip() if date_m else ""
                    sala_str = sala_m.group(1).strip() if sala_m else ""

                    if title:
                        items.append(
                            {
                                "source": "obsidian_kanban",
                                "title": title,
                                "done": done,
                                "date": date_str,
                                "location": sala_str,
                                "raw_details": extra,
                            }
                        )
            except Exception as e:
                logger.warning(f"[ProactiveHub] Erro ao ler Atividades e Provas: {e}")

        # B) Calendário do College
        cal_dir = self.vault_path / "College" / "Calendar"
        if cal_dir.exists():
            try:
                for f in sorted(cal_dir.glob("*.md")):
                    # Padrão: YYYY-MM-DD Disciplina - Prova X.md
                    m_date = re.match(r"^(\d{4}-\d{2}-\d{2})\s+(.*)$", f.stem)
                    if m_date:
                        date_str = m_date.group(1)
                        desc = m_date.group(2)
                        items.append(
                            {
                                "source": "obsidian_college_calendar",
                                "title": desc,
                                "done": False,
                                "date": date_str,
                                "location": "Faculdade",
                                "raw_details": f"Registro no calendário acadêmico: {f.name}",
                            }
                        )
            except Exception as e:
                logger.warning(f"[ProactiveHub] Erro ao escanear calendário do College: {e}")

        return items

    def get_upcoming_briefing(self) -> dict[str, Any]:
        """Compila um resumo estruturado para o briefing matinal e conversa da Aigis."""
        all_items = self.scan_obsidian_tasks_and_exams()
        pending_items = [it for it in all_items if not it.get("done")]

        briefing_text_lines = []
        for it in pending_items[:5]:
            line = f"- {it['title']}"
            if it.get("date"):
                line += f" (Data: {it['date']})"
            if it.get("location"):
                line += f" [Local: {it['location']}]"
            briefing_text_lines.append(line)

        briefing_summary = "\n".join(briefing_text_lines) if briefing_text_lines else "Nenhum compromisso ou prova pendente no momento."

        return {
            "total_pending": len(pending_items),
            "items": pending_items,
            "summary_text": briefing_summary,
            "generated_at": datetime.now().isoformat(),
        }

    # =========================================================================
    # 2. Conector Google Calendar & Gmail (Stubs prontos para OAuth2)
    # =========================================================================

    def is_google_configured(self) -> bool:
        """Verifica se existem credenciais do Google configuradas localmente."""
        cred_file = Path("credentials.json")
        token_file = Path("token.json")
        return cred_file.exists() or token_file.exists()

    async def fetch_google_calendar_events(self, max_results: int = 5) -> list[dict[str, Any]]:
        """
        Consulta os próximos eventos do Google Calendar se as credenciais existirem.
        Caso contrário, retorna lista vazia de forma graciosa.
        """
        if not self.is_google_configured():
            return []

        # Stub de execução OAuth2 seguro
        try:
            from google.oauth2.credentials import Credentials
            from googleapiclient.discovery import build

            token_path = Path("token.json")
            if not token_path.exists():
                return []

            creds = Credentials.from_authorized_user_file(str(token_path))
            service = build("calendar", "v3", credentials=creds)

            now = datetime.utcnow().isoformat() + "Z"
            events_result = await asyncio.to_thread(
                service.events()
                .list(
                    calendarId="primary",
                    timeMin=now,
                    maxResults=max_results,
                    singleEvents=True,
                    orderBy="startTime",
                )
                .execute
            )
            events = events_result.get("items", [])
            parsed = []
            for ev in events:
                start = ev.get("start", {}).get("dateTime", ev.get("start", {}).get("date"))
                end = ev.get("end", {}).get("dateTime", ev.get("end", {}).get("date"))
                parsed.append(
                    {
                        "id": ev.get("id", ""),
                        "source": "google_calendar",
                        "title": ev.get("summary", "Sem título"),
                        "date": start,
                        "end": end,
                        "location": ev.get("location", ""),
                        "details": ev.get("description", ""),
                    }
                )
            return parsed
        except Exception as e:
            logger.warning(f"[ProactiveHub] Google Calendar indisponível: {e}")
            return []

    async def fetch_unread_gmails(self, max_results: int = 5) -> list[dict[str, Any]]:
        """
        Consulta os emails recentes não lidos ou importantes na Caixa de Entrada do Gmail.
        """
        if not self.is_google_configured():
            return []

        try:
            from google.oauth2.credentials import Credentials
            from googleapiclient.discovery import build

            token_path = Path("token.json")
            if not token_path.exists():
                return []

            creds = Credentials.from_authorized_user_file(str(token_path))
            service = build("gmail", "v1", credentials=creds)

            # Busca mensagens não lidas na caixa de entrada, filtrando promoções e redes sociais
            # Exclui categorias automatizadas comuns do Gmail: promotions, social, spam, trash
            query = "is:unread in:inbox -category:promotions -category:social -category:spam"
            results = await asyncio.to_thread(
                service.users()
                .messages()
                .list(userId="me", q=query, maxResults=max_results * 4)
                .execute
            )
            messages = results.get("messages", [])
            parsed_emails = []

            for msg_ref in messages:
                if len(parsed_emails) >= max_results:
                    break

                msg_data = await asyncio.to_thread(
                    service.users().messages().get(userId="me", id=msg_ref["id"], format="full").execute
                )
                headers_raw = msg_data.get("payload", {}).get("headers", [])
                headers_dict = {h["name"].lower(): h["value"] for h in headers_raw}

                subject = headers_dict.get("subject", "Sem assunto")
                sender = headers_dict.get("from", "Desconhecido")
                date = headers_dict.get("date", "")
                snippet = msg_data.get("snippet", "")

                # Se o assunto contiver [IMPORTANTE] ou [URGENTE], tem prioridade e passa
                is_explicit_important = bool(re.search(r"\[?(importante|urgente)\]?", subject, re.IGNORECASE))

                if not is_explicit_important:
                    # 1. Filtra qualquer mailing list / newsletter (List-Unsubscribe, List-Id, etc.)
                    if any(h in headers_dict for h in ("list-unsubscribe", "list-id", "list-post", "list-owner", "precedence")):
                        continue

                    # 2. Filtra remetentes automáticos/newsletters/no-reply
                    sender_lower = sender.lower()
                    if any(re.search(pat, sender_lower) for pat in AUTOMATED_SENDER_PATTERNS):
                        continue

                    # 3. Filtra padrões de assuntos automatizados comuns
                    subj_lower = subject.lower()
                    if any(
                        k in subj_lower
                        for k in (
                            "security alert",
                            "alerta de segurança",
                            "security notification",
                            "got 5 minutes",
                            "the monthly build",
                            "black friday",
                            "desconto",
                            "cupom",
                            "termo atualizado",
                            "novas vagas semelhantes",
                            "está contratando:",
                            "recrutando agora",
                            "edição #",
                            "edicao #",
                            "boletim",
                            "newsletter",
                        )
                    ):
                        continue

                parsed_emails.append({
                    "id": msg_ref["id"],
                    "subject": subject,
                    "sender": sender,
                    "date": date,
                    "snippet": snippet,
                })

            return parsed_emails
        except Exception as e:
            logger.warning(f"[ProactiveHub] Gmail indisponível: {e}")
            return []

    # =========================================================================
    # 3. Disparador de Alertas para Barramento e Discord
    # =========================================================================

    async def broadcast_briefing_to_bus(self):
        """Publica o briefing compilado (Obsidian + Google Calendar + Gmail) no Redis para consumo de Voz e Interfaces."""
        briefing = self.get_upcoming_briefing()
        
        # Agrega Google Calendar se disponível
        g_events = await self.fetch_google_calendar_events(5)
        if g_events:
            # Formata eventos do Google Calendar com dia da semana e hora amigável
            DIAS_SEMANA = ["Segunda-feira", "Terça-feira", "Quarta-feira", "Quinta-feira", "Sexta-feira", "Sábado", "Domingo"]
            g_lines = []
            for ev in g_events:
                dt_str = ev.get("date", "")
                label = ev["title"]
                try:
                    dt = datetime.fromisoformat(dt_str)
                    dia_nome = DIAS_SEMANA[dt.weekday()]
                    hora_min = dt.strftime("%H:%M")
                    dia_mes = dt.strftime("%d/%m")
                    g_lines.append(f"- 📅 {label} ({dia_nome}, {dia_mes} às {hora_min})")
                except Exception:
                    g_lines.append(f"- 📅 {label} ({dt_str})")

            briefing["summary_text"] += "\n\nGoogle Calendar:\n" + "\n".join(g_lines)
            briefing["items"].extend(g_events)
            briefing["total_pending"] += len(g_events)

        # Agrega Gmail se disponível
        g_emails = await self.fetch_unread_gmails(3)
        if g_emails:
            em_lines = [f"- ✉️ De: {em['sender']} | Assunto: {em['subject']}" for em in g_emails]
            briefing["summary_text"] += "\n\nEmails Recentes Não Lidos:\n" + "\n".join(em_lines)

        # Agrega tarefas ativas do task_ledger (estado persistente)
        active_tasks: list[dict[str, Any]] = []
        try:
            from memory.storage import MemoryStorage

            st = MemoryStorage()
            with st._get_connection() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, title, status FROM task_ledger
                    WHERE user_id = 'local:owner' AND status != 'done'
                    ORDER BY updated_at DESC LIMIT 5;
                    """
                )
                active_tasks = [{"id": r[0], "title": r[1], "status": r[2]} for r in cur.fetchall()]
            if active_tasks:
                tl_lines = [f"- 🗂️ [#{t['id']}] {t['title']} ({t['status']})" for t in active_tasks]
                briefing["summary_text"] += "\n\nTarefas Ativas (Ledger):\n" + "\n".join(tl_lines)
        except Exception:  # noqa: BLE001
            pass

        # Agrega digest diário de fatos de alto risco retidos para revisão humana
        pending_facts: list[dict[str, Any]] = []
        try:
            from memory.risk_policy import read_pending_facts

            pending_facts = read_pending_facts(limit=10)
            if pending_facts:
                pf_lines = [
                    f"- 🔒 {p['subject']} → {p['predicate']} → {p['object']}"
                    for p in pending_facts
                ]
                briefing["summary_text"] += (
                    "\n\nFatos Pendentes de Revisão Humana:\n" + "\n".join(pf_lines)
                )
        except Exception:  # noqa: BLE001
            pass

        payload = {
            "type": "daily_briefing",
            "summary": briefing["summary_text"],
            "total_pending": briefing["total_pending"] + len(active_tasks),
            "emails": g_emails,
            "active_tasks": active_tasks,
            "pending_facts_count": len(pending_facts),
            "timestamp": datetime.now().isoformat(),
        }
        await self.bus.publish(CH_PROACTIVE_ALERTS, payload)
        # Salva o último briefing no estado efêmero do Redis (válido por 12 horas)
        await self.bus.set_state("daily_briefing", payload, expire_seconds=43200)
        return briefing

    async def check_new_emails_and_notify(self):
        """
        Verifica se chegaram novos emails importantes ou diretos
        e publica no canal #aigis-inbox do Discord com alerta.
        """
        try:
            emails = await self.fetch_unread_gmails(max_results=5)
            notified_emails = self._load_notified_emails()

            # Resgata também histórico do Redis para sincronização redundante
            redis_notified = await self.bus.get_state("notified_emails") or []
            if isinstance(redis_notified, list):
                notified_emails.update(redis_notified)

            for em in emails:
                em_id = em["id"]
                if em_id in notified_emails:
                    continue

                subject = em.get("subject", "Sem assunto")
                sender = em.get("sender", "Desconhecido")
                snippet = em.get("snippet", "")

                # Detecta se é alta prioridade ou email direto (configurável via .env/seed)
                from memory.seed_loader import load_urgent_email_keywords

                urgent_kws = load_urgent_email_keywords()
                is_urgent = any(k in subject.lower() for k in urgent_kws)
                priority = "Alta" if is_urgent else "Normal"

                payload = {
                    "type": "inbox_alert",
                    "sender": sender,
                    "subject": subject,
                    "summary": snippet or "Novo email recebido na caixa de entrada.",
                    "date_str": em.get("date", ""),
                    "priority": priority,
                    "ping_owner": is_urgent,
                }
                await self.bus.publish_proactive_alert(payload)
                self._save_notified_email(em_id)
                notified_emails.add(em_id)
                await self.bus.set_state("notified_emails", list(notified_emails)[-100:])
                logger.info(f"[ProactiveHub] Alerta de novo email emitido no Discord: '{subject}'")

        except Exception as e:
            logger.debug(f"[ProactiveHub] Erro na checagem de emails: {e}")

    async def check_upcoming_reminders_and_ping(self):
        """
        Verifica se há algum compromisso começando nos próximos 15 a 30 minutos
        e envia um alerta de ping ativo no Discord.
        """
        try:
            now = datetime.now().astimezone()
            events = await self.fetch_google_calendar_events(max_results=5)
            notified_cache = await self.bus.get_state("notified_reminders") or []

            for ev in events:
                dt_str = ev.get("date", "")
                ev_title = ev.get("title", "Compromisso")
                ev_id = f"{ev_title}_{dt_str}"

                if ev_id in notified_cache:
                    continue

                try:
                    dt = datetime.fromisoformat(dt_str)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=now.tzinfo)

                    diff_min = (dt - now).total_seconds() / 60.0

                    # Se o evento começa entre 0 e 30 minutos a partir de agora:
                    if 0 <= diff_min <= 30:
                        payload = {
                            "type": "agenda_alert",
                            "title": f"🔔 Lembrete: {ev_title} em breve!",
                            "time_str": f"Em ~{int(diff_min)} minutos ({dt.strftime('%H:%M')})",
                            "details": ev.get("details") or "Seu próximo compromisso está prestes a começar.",
                            "location": ev.get("location", ""),
                            "ping_owner": True,
                        }
                        await self.bus.publish_proactive_alert(payload)
                        notified_cache.append(ev_id)
                        # Mantém cache dos últimos 50 lembretes disparados
                        await self.bus.set_state("notified_reminders", notified_cache[-50:], expire_seconds=86400)
                        logger.info(f"[ProactiveHub] Ping de lembrete emitido para '{ev_title}' ({int(diff_min)}m)")
                except Exception as ex:
                    logger.debug(f"[ProactiveHub] Erro ao processar data {dt_str}: {ex}")
        except Exception as e:
            logger.debug(f"[ProactiveHub] Erro na checagem de lembretes: {e}")

    async def _safe_activity_summary(self, days: int = 1) -> dict[str, Any]:
        try:
            return await self.storage.get_activity_summary(days=days)
        except Exception:
            return {}

    @staticmethod
    def _logged_minutes_for_habit(summary: dict[str, Any], keywords: tuple[str, ...]) -> int:
        by_project = summary.get("by_project") or {}
        total_secs = 0
        for proj_name, secs in by_project.items():
            low = str(proj_name).lower()
            if any(kw in low for kw in keywords):
                total_secs += int(secs or 0)
        return total_secs // 60

    @staticmethod
    def _format_greeting_prefix() -> str:
        try:
            from core.persona import PersonaManager

            hon = PersonaManager.get_instance().get_honorific()
            if hon:
                return f"{hon}, "
        except Exception:
            pass
        return ""

    @staticmethod
    def _parse_hhmm(hhmm: str) -> int | None:
        parts = str(hhmm or "").strip().split(":")
        if len(parts) != 2:
            return None
        try:
            hour, minute = int(parts[0]), int(parts[1])
        except ValueError:
            return None
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        return hour * 60 + minute

    @classmethod
    def _is_within_window(
        cls,
        now: datetime,
        start_hhmm: str,
        end_hhmm: str,
        weekdays_only: bool = False,
    ) -> bool:
        if weekdays_only and now.weekday() >= 5:
            return False
        start_min = cls._parse_hhmm(start_hhmm)
        end_min = cls._parse_hhmm(end_hhmm)
        if start_min is None or end_min is None:
            return False
        now_min = now.hour * 60 + now.minute
        if start_min <= end_min:
            return start_min <= now_min <= end_min
        return now_min >= start_min or now_min <= end_min

    @staticmethod
    def _find_early_morning_event(events: list[dict[str, Any]], before_hour: int = 9) -> dict[str, Any] | None:
        for ev in events:
            raw_date = str(ev.get("date") or "")
            if "T" not in raw_date:
                continue
            try:
                dt = datetime.fromisoformat(raw_date)
                if dt.hour < before_hour:
                    return ev
            except Exception:
                continue
        return None

    async def check_autonomous_initiative(self):
        """
        Gatilho de iniciativa autônoma e humanizada ancorada na realidade:
        - Check de sono/saúde nas madrugadas (cita foco ativo e evento matinal real do Google Calendar).
        - Acompanhamento genérico de hábitos configurados em memória (`data/habits.json` / `user_seed.json`).
        """
        try:
            from memory.seed_loader import load_tracked_habits

            now = datetime.now().astimezone()
            today_str = now.strftime("%Y-%m-%d")
            current_activity = await self.bus.get_state("current_activity")
            activity_summary = await self._safe_activity_summary(days=1)
            greeting = self._format_greeting_prefix()

            # 1. Guardiã do Sono e Saúde (entre 23h30 e 04h00 em dias de semana)
            is_late_night = (now.hour == 23 and now.minute >= 30) or (0 <= now.hour < 4)
            if is_late_night and now.weekday() < 5:
                sleep_key = f"initiative:sleep_check_{today_str}"
                already_warned = await self.bus.get_state(sleep_key)
                if not already_warned:
                    active_label = ""
                    should_warn = True
                    if isinstance(current_activity, dict) and current_activity.get("updated_at"):
                        try:
                            upd = datetime.fromisoformat(str(current_activity["updated_at"]))
                            if upd.tzinfo is None:
                                upd = upd.replace(tzinfo=now.tzinfo)
                            idle_min = (now - upd).total_seconds() / 60.0
                            if idle_min > 15:
                                should_warn = False
                            else:
                                active_label = str(
                                    current_activity.get("project")
                                    or current_activity.get("app_class")
                                    or ""
                                )
                        except Exception:
                            pass

                    if should_warn:
                        events = await self.fetch_google_calendar_events(max_results=3)
                        early_ev = self._find_early_morning_event(events, before_hour=9)
                        ctx_hint = f" (no `{active_label}`)" if active_label else ""
                        if early_ev is not None:
                            ev_title = str(early_ev.get("title") or "compromisso matinal")
                            ev_time = ""
                            try:
                                ev_time = datetime.fromisoformat(str(early_ev.get("date"))).strftime("%H:%M")
                            except Exception:
                                pass
                            time_suffix = f" às {ev_time}" if ev_time else ""
                            msg = (
                                f"🌙 {greeting}já passa das 23h30{ctx_hint} e você tem **{ev_title}**{time_suffix} amanhã! "
                                "Não acha melhor encerrar por hoje e descansar um pouco?"
                            )
                        else:
                            msg = (
                                f"🌙 {greeting}já passa das 23h30{ctx_hint}! "
                                "Lembre-se de não virar a noite direto — o descanso também faz parte do rendimento."
                            )
                        payload = {
                            "type": "initiative_message",
                            "channel": "aigis-feed",
                            "content": msg,
                            "ping_owner": False,
                        }
                        await self.bus.publish_proactive_alert(payload)
                        await self.bus.set_state(sleep_key, True, expire_seconds=28800)
                        logger.info("[ProactiveHub] Iniciativa autônoma: check de sono/saúde disparado.")

            # 2. Acompanhamento Genérico de Hábitos (lidos dinamicamente da memória/config)
            for habit in load_tracked_habits(habits_path=self.habits_path):
                if not self._is_within_window(
                    now,
                    habit["start_hhmm"],
                    habit["end_hhmm"],
                    weekdays_only=habit.get("weekdays_only", False),
                ):
                    continue

                habit_key = f"initiative:habit_{habit['id']}_{today_str}"
                already_asked = await self.bus.get_state(habit_key)
                if already_asked:
                    continue

                mins = self._logged_minutes_for_habit(activity_summary, tuple(habit["keywords"]))
                min_target = int(habit.get("min_minutes", 15))
                habit_name = habit["name"]
                if mins >= min_target:
                    msg = (
                        f"✨ {greeting}vi que você já dedicou **{mins} min** a **{habit_name}** hoje! "
                        "Excelente consistência."
                    )
                else:
                    msg = (
                        f"💡 {greeting}fechando a janela de **{habit_name}** ({habit['start_hhmm']}–{habit['end_hhmm']}). "
                        "Conseguiu avançar hoje ou quer replanejar para mais tarde?"
                    )

                payload = {
                    "type": "initiative_message",
                    "channel": habit.get("channel") or "aigis-agenda",
                    "content": msg,
                    "ping_owner": False,
                }
                await self.bus.publish_proactive_alert(payload)
                await self.bus.set_state(habit_key, True, expire_seconds=43200)
                logger.info(f"[ProactiveHub] Iniciativa autônoma: follow-up de hábito '{habit_name}' disparado.")

        except Exception as e:
            logger.debug(f"[ProactiveHub] Erro na iniciativa autônoma: {e}")

    async def check_focus_drift(self, drift_threshold_minutes: int = 15) -> bool:
        """
        Detecta desvio de foco quando há evento ativo no Google Calendar (`start <= now <= end`)
        e a janela atual está em categoria `lazer` há pelo menos `drift_threshold_minutes`.
        """
        try:
            current_activity = await self.bus.get_state("current_activity")
            if not isinstance(current_activity, dict):
                return False
            if current_activity.get("category") != "lazer":
                return False

            started_raw = current_activity.get("started_at")
            if not started_raw:
                return False

            now = datetime.now().astimezone()
            started_dt = datetime.fromisoformat(str(started_raw))
            if started_dt.tzinfo is None:
                started_dt = started_dt.replace(tzinfo=now.tzinfo)
            elapsed_min = (now - started_dt).total_seconds() / 60.0
            if elapsed_min < float(drift_threshold_minutes):
                return False

            events = await self.fetch_google_calendar_events(max_results=5)
            for ev in events:
                start_raw = ev.get("date")
                if not start_raw or "T" not in str(start_raw):
                    continue
                try:
                    dt_start = datetime.fromisoformat(str(start_raw))
                    if dt_start.tzinfo is None:
                        dt_start = dt_start.replace(tzinfo=now.tzinfo)
                    end_raw = ev.get("end")
                    if end_raw and "T" in str(end_raw):
                        dt_end = datetime.fromisoformat(str(end_raw))
                        if dt_end.tzinfo is None:
                            dt_end = dt_end.replace(tzinfo=now.tzinfo)
                    else:
                        dt_end = dt_start + timedelta(hours=1)
                except Exception:
                    continue

                if dt_start <= now <= dt_end:
                    ev_id = ev.get("id") or f"{ev.get('title', 'evt')}_{start_raw}"
                    drift_key = f"initiative:focus_drift_{ev_id}"
                    if await self.bus.get_state(drift_key):
                        return False

                    app_label = current_activity.get("project") or current_activity.get("app_class") or "Lazer"
                    greeting = self._format_greeting_prefix()
                    payload = {
                        "type": "initiative_message",
                        "channel": "aigis-agenda",
                        "content": (
                            f"🎯 {greeting}você está com **{ev.get('title', 'um compromisso')}** na agenda agora "
                            f"e já faz ~{int(elapsed_min)} min em **{app_label}**. Quer retomar o bloco ou replanejar o horário?"
                        ),
                        "ping_owner": False,
                    }
                    await self.bus.publish_proactive_alert(payload)
                    await self.bus.set_state(drift_key, True, expire_seconds=3600)
                    logger.info(f"[ProactiveHub] Alerta de desvio de foco emitido para '{ev.get('title')}'.")
                    return True
        except Exception as e:
            logger.debug(f"[ProactiveHub] Erro ao checar desvio de foco: {e}")
        return False

    async def sync_agenda_to_discord(self, discord_hub: Any):
        """Varre itens pendentes e publica novos eventos em #aigis-agenda."""
        briefing = self.get_upcoming_briefing()
        for item in briefing["items"][:3]:
            try:
                await discord_hub.post_agenda_event(
                    title=item["title"],
                    time_str=item.get("date") or "A definir",
                    details=item.get("raw_details", ""),
                    location=item.get("location", ""),
                    ping_owner=False,
                )
            except Exception as e:
                logger.error(f"[ProactiveHub] Erro ao postar no Discord: {e}")
