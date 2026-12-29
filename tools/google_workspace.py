"""Ferramentas de integração com Google Workspace (Calendar, Drive e Gmail)."""

from __future__ import annotations

import base64
import io
import json
import re
from datetime import datetime, timedelta
from pathlib import Path

from memory.seed_loader import load_urgent_email_keywords


def _get_category_color(title: str, user_color: str | None = None) -> str:
    """Retorna o ColorId do Google Calendar (1 a 11) com base no contexto do evento."""
    if user_color:
        cmap = {
            "azul": "9",
            "lavanda": "1",
            "verde": "2",
            "roxo": "3",
            "vermelho": "11",
            "amarelo": "5",
            "laranja": "6",
            "cinza": "8",
        }
        if str(user_color).lower() in cmap:
            return cmap[str(user_color).lower()]
        if str(user_color).isdigit() and 1 <= int(user_color) <= 11:
            return str(user_color)

    t = title.lower()
    if any(k in t for k in ("idioma", "leitura", "língua", "lingua", "curso", "vocabulário", "vocabulario")):
        return "2"
    if any(k in t for k in ("código", "codigo", "programação", "programacao", "dev", "projeto", "engenharia")):
        return "3"
    if any(k in t for k in ("faculdade", "universidade", "aula", "prova", "trabalho acadêmico", "tcc")):
        return "6"
    if any(k in t for k in ("urgente", "deadline", "entrega", "médico", "dentista")):
        return "11"
    return "9"


def _build_google_service(api: str, version: str):
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    token_path = Path("token.json")
    if not token_path.exists():
        return None
    creds = Credentials.from_authorized_user_file(str(token_path))
    return build(api, version, credentials=creds)


def create_calendar_event(
    title: str,
    start_time: str,
    end_time: str | None = None,
    date: str | None = None,
    recurrence: str | None = None,
    color: str | None = None,
    description: str = "",
    location: str = "",
) -> str:
    """Cria um novo evento/apontamento na agenda do Google Calendar do usuário."""
    try:
        service = _build_google_service("calendar", "v3")
        if service is None:
            return json.dumps(
                {"success": False, "error": "Credenciais do Google Calendar não encontradas (token.json ausente)."},
                ensure_ascii=False,
            )

        now = datetime.now()
        target_date = now.date()
        dias_map = {
            "segunda": 0,
            "segunda-feira": 0,
            "terca": 1,
            "terça": 1,
            "terca-feira": 1,
            "terça-feira": 1,
            "quarta": 2,
            "quarta-feira": 2,
            "quinta": 3,
            "quinta-feira": 3,
            "sexta": 4,
            "sexta-feira": 4,
            "sabado": 5,
            "sábado": 5,
            "domingo": 6,
        }

        if date:
            clean_date = date.strip().lower()
            if clean_date in ("amanhã", "amanha"):
                target_date = (now + timedelta(days=1)).date()
            elif clean_date == "hoje":
                target_date = now.date()
            elif clean_date in dias_map:
                days_ahead = (dias_map[clean_date] - now.weekday()) % 7 or 7
                target_date = (now + timedelta(days=days_ahead)).date()
            else:
                try:
                    target_date = datetime.strptime(clean_date, "%Y-%m-%d").date()
                except Exception:
                    pass

        if "T" in start_time:
            start_iso = start_time
        else:
            m = re.match(r"^(\d{1,2}):(\d{2})$", start_time.strip())
            if m:
                hh, mm = int(m.group(1)), int(m.group(2))
                start_iso = datetime(target_date.year, target_date.month, target_date.day, hh, mm).strftime(
                    "%Y-%m-%dT%H:%M:00-03:00"
                )
            else:
                start_iso = f"{target_date.isoformat()}T{start_time}:00-03:00"

        if not end_time or "T" not in end_time:
            try:
                end_iso = (datetime.fromisoformat(start_iso) + timedelta(hours=1)).isoformat()
            except Exception:
                end_iso = start_iso
        else:
            end_iso = end_time

        chosen_color = _get_category_color(title, color)
        event_body: dict = {
            "summary": title,
            "description": description,
            "location": location,
            "colorId": chosen_color,
            "start": {"dateTime": start_iso, "timeZone": "America/Sao_Paulo"},
            "end": {"dateTime": end_iso, "timeZone": "America/Sao_Paulo"},
        }

        if recurrence:
            rec_clean = recurrence.strip().lower()
            if any(
                k in rec_clean
                for k in ("dias_uteis", "dias de semana", "segunda a sexta", "weekdays", "exceto sábado e domingo", "sem fim de semana")
            ):
                event_body["recurrence"] = ["RRULE:FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"]
            elif any(k in rec_clean for k in ("semanal", "semana", "weekly")):
                event_body["recurrence"] = ["RRULE:FREQ=WEEKLY"]
            elif any(k in rec_clean for k in ("diario", "diário", "dia", "daily")):
                event_body["recurrence"] = ["RRULE:FREQ=DAILY"]
            elif any(k in rec_clean for k in ("mensal", "mês", "mes", "monthly")):
                event_body["recurrence"] = ["RRULE:FREQ=MONTHLY"]
            elif rec_clean.startswith("rrule:"):
                event_body["recurrence"] = [recurrence.upper()]

        created = service.events().insert(calendarId="primary", body=event_body).execute()
        return json.dumps(
            {
                "success": True,
                "event_id": created.get("id"),
                "title": title,
                "start": start_iso,
                "end": end_iso,
                "color_id": chosen_color,
                "recurrence": event_body.get("recurrence"),
                "link": created.get("htmlLink", ""),
                "message": f"Evento '{title}' criado com sucesso no Google Calendar para {start_iso} (cor: {chosen_color}) com recorrência {event_body.get('recurrence')}.",
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"Erro ao criar evento: {e}"}, ensure_ascii=False)


def delete_calendar_event(event_id: str | None = None, title: str | None = None) -> str:
    """Remove ou apaga um evento do Google Calendar por ID ou por busca de título."""
    try:
        service = _build_google_service("calendar", "v3")
        if service is None:
            return json.dumps({"success": False, "error": "token.json ausente."}, ensure_ascii=False)

        deleted_ids: list[str] = []
        if event_id:
            service.events().delete(calendarId="primary", eventId=event_id).execute()
            deleted_ids.append(event_id)
        elif title:
            events = service.events().list(calendarId="primary", q=title, maxResults=15).execute().get("items", [])
            matches = [ev for ev in events if title.strip().lower() in ev.get("summary", "").lower()] or events
            for ev in matches:
                try:
                    service.events().delete(calendarId="primary", eventId=ev["id"]).execute()
                    deleted_ids.append(ev["id"])
                except Exception:
                    pass

        if not deleted_ids:
            return json.dumps(
                {"success": False, "error": f"Nenhum evento encontrado para exclusão com '{title or event_id}'."},
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "success": True,
                "message": f"{len(deleted_ids)} evento(s) removido(s) com sucesso da agenda: {', '.join(deleted_ids)}.",
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"Erro ao excluir evento: {e}"}, ensure_ascii=False)


def search_google_drive(query: str, max_results: int = 5) -> str:
    """Pesquisa arquivos, documentos, planilhas e PDFs no Google Drive do usuário."""
    try:
        drive = _build_google_service("drive", "v3")
        if drive is None:
            return json.dumps({"success": False, "error": "token.json ausente."}, ensure_ascii=False)

        results = drive.files().list(
            q=f"name contains '{query}' and trashed = false",
            pageSize=max_results,
            fields="files(id, name, mimeType, modifiedTime, size)",
        ).execute()
        files = results.get("files", [])
        if not files:
            try:
                files = drive.files().list(
                    q=f"fullText contains '{query}' and trashed = false",
                    pageSize=max_results,
                    fields="files(id, name, mimeType, modifiedTime)",
                ).execute().get("files", [])
            except Exception:
                pass

        if not files:
            return json.dumps(
                {"success": True, "files": [], "message": f"Nenhum arquivo encontrado no Google Drive para '{query}'."},
                ensure_ascii=False,
            )
        return json.dumps({"success": True, "files": files, "count": len(files)}, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"Erro na busca do Drive: {e}"}, ensure_ascii=False)


def read_google_drive_file(file_id: str, max_chars: int = 4000) -> str:
    """Baixa e extrai o conteúdo textual de um arquivo ou Google Doc no Google Drive."""
    try:
        from googleapiclient.http import MediaIoBaseDownload

        drive = _build_google_service("drive", "v3")
        if drive is None:
            return json.dumps({"success": False, "error": "token.json ausente."}, ensure_ascii=False)

        file_meta = drive.files().get(fileId=file_id, fields="name, mimeType").execute()
        mime = file_meta.get("mimeType", "")
        name = file_meta.get("name", "arquivo")

        if mime == "application/vnd.google-apps.document":
            text = drive.files().export(fileId=file_id, mimeType="text/plain").execute().decode("utf-8", errors="replace")
        elif mime == "application/vnd.google-apps.spreadsheet":
            text = drive.files().export(fileId=file_id, mimeType="text/csv").execute().decode("utf-8", errors="replace")
        else:
            request = drive.files().get_media(fileId=file_id)
            fh = io.BytesIO()
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            fh.seek(0)
            text = fh.read().decode("utf-8", errors="replace")

        return json.dumps(
            {
                "success": True,
                "file_name": name,
                "mime_type": mime,
                "content": text[:max_chars],
                "truncated": len(text) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"Erro ao ler arquivo do Drive: {e}"}, ensure_ascii=False)


def read_email_body(email_id: str | None = None, subject_query: str | None = None, max_chars: int = 4000) -> str:
    """Lê o corpo completo e detalhes de um email específico no Gmail."""
    try:
        service = _build_google_service("gmail", "v1")
        if service is None:
            return json.dumps({"success": False, "error": "token.json ausente."}, ensure_ascii=False)

        target_id = email_id
        if not target_id and not subject_query:
            msgs_rec = service.users().messages().list(userId="me", q="is:unread in:inbox", maxResults=1).execute().get("messages", [])
            if msgs_rec:
                target_id = msgs_rec[0]["id"]

        if not target_id and subject_query:
            clean_q = re.sub(r"^(o|a|os|as|do|da|de|um|uma)\s+", "", subject_query.strip().lower())
            clean_q = re.sub(r"\b(e-?mail|mensagem)\b", "", clean_q).strip()
            urgent_kws = load_urgent_email_keywords()
            is_urgency_term = any(u in clean_q for u in urgent_kws)

            try:
                res_unread = service.users().messages().list(userId="me", q="is:unread in:inbox", maxResults=10).execute()
                for m in res_unread.get("messages", []):
                    m_meta = service.users().messages().get(userId="me", id=m["id"], format="metadata").execute()
                    m_headers = {h["name"].lower(): h["value"] for h in m_meta.get("payload", {}).get("headers", [])}
                    m_subj = m_headers.get("subject", "").lower()
                    if is_urgency_term and any(u in m_subj for u in urgent_kws):
                        target_id = m["id"]
                        break
                    terms = [t for t in re.findall(r"[\w]+", clean_q) if len(t) > 2]
                    if terms and any(t in m_subj for t in terms):
                        target_id = m["id"]
                        break
            except Exception:
                pass

            if not target_id:
                msgs = service.users().messages().list(userId="me", q=f'subject:"{clean_q or subject_query}"', maxResults=1).execute().get("messages", [])
                if msgs:
                    target_id = msgs[0]["id"]
                else:
                    msgs_broad = service.users().messages().list(userId="me", q=clean_q or subject_query, maxResults=1).execute().get("messages", [])
                    if msgs_broad:
                        target_id = msgs_broad[0]["id"]

        if not target_id:
            return json.dumps(
                {"success": False, "error": f"Nenhum email localizado para '{subject_query or email_id}'."},
                ensure_ascii=False,
            )

        msg = service.users().messages().get(userId="me", id=target_id, format="full").execute()
        payload = msg.get("payload", {})
        headers = payload.get("headers", [])
        subject = next((h["value"] for h in headers if h["name"].lower() == "subject"), "Sem assunto")
        sender = next((h["value"] for h in headers if h["name"].lower() == "from"), "Desconhecido")
        date = next((h["value"] for h in headers if h["name"].lower() == "date"), "")

        body_text = ""
        parts = [payload]
        while parts:
            p = parts.pop(0)
            if p.get("mimeType") == "text/plain" and p.get("body", {}).get("data"):
                body_text += base64.urlsafe_b64decode(p["body"]["data"]).decode("utf-8", errors="replace") + "\n"
            elif p.get("parts"):
                parts.extend(p["parts"])

        body_clean = re.sub(r"\n{3,}", "\n\n", body_text or msg.get("snippet", "")).strip()
        return json.dumps(
            {
                "success": True,
                "id": target_id,
                "subject": subject,
                "sender": sender,
                "date": date,
                "body": body_clean[:max_chars],
                "truncated": len(body_clean) > max_chars,
            },
            ensure_ascii=False,
        )
    except Exception as e:  # noqa: BLE001
        return json.dumps({"success": False, "error": f"Erro ao ler corpo do email: {e}"}, ensure_ascii=False)


CREATE_CALENDAR_EVENT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_calendar_event",
        "description": "Cria um novo evento, reunião ou compromisso diretamente na agenda do Google Calendar do usuário.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Título ou resumo do evento."},
                "start_time": {"type": "string", "description": "Horário de início ('HH:MM' ou ISO completo)."},
                "date": {"type": "string", "description": "Data ('YYYY-MM-DD', dia da semana, 'hoje' ou 'amanhã')."},
                "recurrence": {"type": "string", "description": "Regra de repetição ('semanal', 'diário', 'mensal' ou 'RRULE:...')."},
                "end_time": {"type": "string", "description": "Horário de término (opcional, padrão: +1h)."},
                "description": {"type": "string", "description": "Descrição detalhada do evento (opcional)."},
                "location": {"type": "string", "description": "Local físico ou link da reunião (opcional)."},
            },
            "required": ["title", "start_time"],
        },
    },
}

DELETE_CALENDAR_EVENT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "delete_calendar_event",
        "description": "Exclui um evento da agenda do Google Calendar por título ou ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Título do evento a ser excluído."},
                "event_id": {"type": "string", "description": "ID exato do evento (opcional)."},
            },
        },
    },
}

SEARCH_GOOGLE_DRIVE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_google_drive",
        "description": "Pesquisa arquivos, documentos, PDFs ou planilhas armazenados no Google Drive do usuário.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Nome ou palavra-chave para buscar no Google Drive."},
                "max_results": {"type": "integer", "description": "Número máximo de arquivos a retornar (padrão: 5)."},
            },
            "required": ["query"],
        },
    },
}

READ_GOOGLE_DRIVE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_google_drive_file",
        "description": "Lê o conteúdo textual de um arquivo ou Google Doc no Google Drive pelo seu file_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "ID exclusivo do arquivo no Google Drive."},
            },
            "required": ["file_id"],
        },
    },
}

READ_EMAIL_BODY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_email_body",
        "description": "Lê o conteúdo completo de um email no Gmail por ID da mensagem ou por busca de assunto.",
        "parameters": {
            "type": "object",
            "properties": {
                "subject_query": {"type": "string", "description": "Termo ou palavra-chave no assunto do email."},
                "email_id": {"type": "string", "description": "ID exato da mensagem no Gmail (opcional)."},
            },
        },
    },
}
