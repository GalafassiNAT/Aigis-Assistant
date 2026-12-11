"""Vigilância de Atividades & Contexto de Tela Orientada a Eventos (Hyprland IPC, 0% GPU).

Escuta o socket IPC `.socket2.sock` do Hyprland para classificar janelas em foco,
acumular blocos produtivos/estudo/hábito/lazer no PostgreSQL (`activity_sessions`)
e manter `state:current_activity` atualizado em tempo real no Redis sem consumir GPU.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from loguru import logger

from core.bus import CH_PRESENCE_STATE, EventBus
from memory.storage import MemoryStorage
from perception.window_providers import (
    WindowFocusProvider,
    WindowInfo,
    detect_window_provider,
    discover_hyprland_socket2,
)

CONFIG_RULES_PATH = Path(os.getenv("AIGIS_ACTIVITY_RULES_PATH", "data/activity_rules.json"))

_DISCOVERED_PROJECTS_CACHE: tuple[tuple[str, str], ...] | None = None

_IDE_CLASSES: frozenset[str] = frozenset(
    {
        "code",
        "code-oss",
        "vscodium",
        "cursor",
        "kitty",
        "alacritty",
        "foot",
        "wezterm",
        "org.wezfurlong.wezterm",
        "nvim",
        "neovide",
        "zed",
        "antigravity",
    }
)

_EDU_YT_KEYWORDS: tuple[str, ...] = (
    "aula",
    "curso",
    "lecture",
    "tutorial",
    "sistemas",
    "algoritmo",
    "python",
    "rust",
    "linux",
    "distribu",
    "compilador",
    "mit ",
    "stanford",
    "documentário",
    "palestra",
)

_HABIT_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("anki", "Anki"),
    ("duolingo", "Idiomas"),
)

_STUDY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("notebooklm", "NotebookLM"),
    ("gemini notebook", "NotebookLM"),
    ("obsidian", "Obsidian Vault"),
    ("tcc", "TCC"),
    ("arxiv", "Artigos"),
    ("scholar", "Pesquisa Acadêmica"),
    ("slides", "Slides"),
    ("aula", "Aulas"),
    ("prova", "Provas"),
    ("zotero", "Pesquisa Acadêmica"),
    ("estudo", "Estudos"),
    ("pesquisa", "Pesquisa"),
)

_LEISURE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("youtube", "YouTube"),
    ("twitch", "Twitch"),
    ("netflix", "Netflix"),
    ("prime video", "Prime Video"),
    ("steam", "Steam"),
    ("lutris", "Jogos"),
    ("heroic", "Jogos"),
    ("spotify", "Spotify"),
    ("reddit", "Reddit"),
    ("instagram", "Instagram"),
    ("twitter", "X/Twitter"),
    ("x.com", "X/Twitter"),
)

_COMM_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("discord", "Discord"),
    ("telegram", "Telegram"),
    ("whatsapp", "WhatsApp"),
    ("slack", "Slack"),
    ("thunderbird", "Email"),
    ("gmail", "Gmail"),
)


def clear_project_cache() -> None:
    """Limpa o cache em RAM dos repositórios Git descobertos."""
    global _DISCOVERED_PROJECTS_CACHE
    _DISCOVERED_PROJECTS_CACHE = None


def discover_local_projects(projects_dir: Path | None = None) -> tuple[tuple[str, str], ...]:
    """Descobre automaticamente repositórios Git em `PROJECTS_PATH` (0% GPU, <10 ms)."""
    global _DISCOVERED_PROJECTS_CACHE
    if projects_dir is None and _DISCOVERED_PROJECTS_CACHE is not None:
        return _DISCOVERED_PROJECTS_CACHE

    raw_dir = (
        Path(projects_dir)
        if projects_dir is not None
        else Path(os.getenv("PROJECTS_PATH") or str(Path.home() / "Projects"))
    ).expanduser()

    discovered: list[tuple[str, str]] = []
    if raw_dir.exists() and raw_dir.is_dir():
        try:
            for entry in raw_dir.iterdir():
                if entry.is_dir() and (entry / ".git").exists():
                    discovered.append((entry.name.lower(), entry.name))
        except OSError:
            pass

    discovered.sort(key=lambda item: len(item[0]), reverse=True)
    result = tuple(discovered)
    if projects_dir is None:
        _DISCOVERED_PROJECTS_CACHE = result
    return result


def _load_dynamic_habit_keywords() -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = list(_HABIT_KEYWORDS)
    try:
        from memory.seed_loader import load_tracked_habits

        seen = {kw for kw, _ in pairs}
        for habit in load_tracked_habits():
            label = str(habit.get("name") or "").strip()
            for kw in habit.get("keywords") or []:
                kw_l = str(kw).strip().lower()
                if kw_l and kw_l not in seen:
                    seen.add(kw_l)
                    pairs.append((kw_l, label or kw_l))
    except Exception:
        pass
    return tuple(pairs)


def _load_custom_rules() -> list[dict[str, Any]]:
    rules_env = (os.getenv("AIGIS_ACTIVITY_RULES_PATH") or "").strip()
    rules_path = Path(rules_env) if rules_env else CONFIG_RULES_PATH
    if not rules_path.exists():
        return []
    try:
        data = json.loads(rules_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception as e:
        logger.debug(f"[ActivityWatcher] Falha ao carregar {rules_path}: {e}")
        return []


def classify_window(
    app_class: str,
    window_title: str,
    custom_rules: list[dict[str, Any]] | None = None,
    known_projects: tuple[tuple[str, str], ...] | None = None,
    habit_keywords: tuple[tuple[str, str], ...] | None = None,
) -> tuple[str, str, bool]:
    """Classifica janela ativa em `(category, project, is_productive)`."""
    cls_raw = (app_class or "").strip()
    title_raw = (window_title or "").strip()
    cls_l = cls_raw.lower()
    title_l = title_raw.lower()
    combined = f"{cls_l} {title_l}"

    rules = custom_rules if custom_rules is not None else _load_custom_rules()
    for rule in rules:
        m_cls = str(rule.get("match_class") or "").strip().lower()
        m_title = str(rule.get("match_title") or "").strip().lower()
        if m_cls and m_cls not in cls_l:
            continue
        if m_title and not re.search(m_title, title_l):
            continue
        if m_cls or m_title:
            return (
                str(rule.get("category") or "geral"),
                str(rule.get("project") or cls_raw or "desktop"),
                bool(rule.get("is_productive", True)),
            )

    # 1. Hábitos monitorados (dinâmicos de `habits.json`/`seed` + padrões universais)
    active_habits = habit_keywords if habit_keywords is not None else _load_dynamic_habit_keywords()
    for kw, proj_label in active_habits:
        if kw in combined:
            return "habito", proj_label, True

    # 2. Override educacional para YouTube (aulas/tutoriais/estudos)
    if "youtube" in combined:
        if any(edu in title_l for edu in _EDU_YT_KEYWORDS):
            return "estudo", "YouTube Estudo", True
        return "lazer", "YouTube", False

    # 3. Estudos acadêmicos (Obsidian, NotebookLM, PDFs de aula, TCC)
    for kw, study_label in _STUDY_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}", combined):
            return "estudo", study_label, True
    if title_l.endswith(".pdf") and any(w in title_l for w in ("cap", "lista", "aula", "slide", "paper")):
        return "estudo", "Leitura PDF", True

    # 4. Projetos descobertos em `PROJECTS_PATH` e IDEs/terminais
    is_ide_or_term = cls_l in _IDE_CLASSES or any(k in cls_l for k in ("code", "jetbrains", "term"))
    projects_to_match = known_projects if known_projects is not None else discover_local_projects()
    for slug, proj_name in projects_to_match:
        if re.search(rf"\b{re.escape(slug)}\b", combined):
            if is_ide_or_term or cls_l in ("firefox", "chromium", "google-chrome", "brave-browser"):
                return "desenvolvimento", proj_name, True

    if is_ide_or_term:
        inferred = ""
        if " - " in title_raw:
            inferred = title_raw.split(" - ")[-1].strip()
        elif " — " in title_raw:
            inferred = title_raw.split(" — ")[-1].strip()
        return "desenvolvimento", (inferred[:60] or cls_raw or "IDE"), True

    # 5. Lazer
    for kw, leisure_label in _LEISURE_KEYWORDS:
        if kw in combined:
            return "lazer", leisure_label, False

    # 6. Comunicação
    for kw, comm_label in _COMM_KEYWORDS:
        if kw in combined:
            return "comunicacao", comm_label, False

    return "geral", cls_raw or "desktop", True


class ActivityWatcher:
    """Monitor contínuo de atividade desktop/mobile desacoplado via `WindowFocusProvider`."""

    def __init__(
        self,
        storage: MemoryStorage | None = None,
        bus: EventBus | None = None,
        provider: WindowFocusProvider | None = None,
        user_id: str = "local:owner",
        min_session_seconds: int = 15,
        periodic_flush_seconds: int = 300,
    ) -> None:
        self.storage = storage or MemoryStorage()
        self.bus = bus or EventBus.get_instance()
        self.provider = provider or detect_window_provider()
        self.user_id = user_id
        self.min_session_seconds = max(1, int(min_session_seconds))
        self.periodic_flush_seconds = max(30, int(periodic_flush_seconds))
        self._current: dict[str, Any] | None = None
        self._current_workspace: str = ""
        self._running = False
        self._stop_event = asyncio.Event()
        self._custom_rules: list[dict[str, Any]] | None = None

    async def _publish_current_state(self) -> None:
        if not self._current:
            return
        payload = {
            "app_class": self._current["app_class"],
            "window_title": self._current["window_title"][:160],
            "category": self._current["category"],
            "project": self._current["project"],
            "is_productive": self._current["is_productive"],
            "workspace": self._current["workspace"],
            "started_at": self._current["started_at"].isoformat(),
            "updated_at": datetime.now().astimezone().isoformat(),
        }
        await self.bus.set_state("current_activity", payload, expire_seconds=900)
        await self.bus.publish(CH_PRESENCE_STATE, {"type": "window_focus", **payload})

    async def _flush_current_session(self, ended_at: datetime | None = None) -> int | None:
        if not self._current:
            return None
        end_dt = ended_at or datetime.now().astimezone()
        start_dt = self._current["started_at"]
        duration = int((end_dt - start_dt).total_seconds())
        if duration < self.min_session_seconds:
            return None

        session_id = await self.storage.add_activity_session(
            app_class=self._current["app_class"],
            window_title=self._current["window_title"],
            category=self._current["category"],
            project=self._current["project"],
            started_at=start_dt,
            ended_at=end_dt,
            duration_seconds=duration,
            is_productive=self._current["is_productive"],
            source="desktop",
            metadata={"workspace": self._current["workspace"]},
            user_id=self.user_id,
        )
        return session_id

    async def handle_window_change(
        self,
        app_class: str,
        window_title: str,
        workspace: str = "",
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Processa troca de foco/janela, consolidando o bloco anterior se >= threshold."""
        ts = now or datetime.now().astimezone()
        if workspace:
            self._current_workspace = workspace

        category, project, is_productive = classify_window(
            app_class, window_title, custom_rules=self._custom_rules
        )
        clean_cls = (app_class or "").strip() or "desktop"
        clean_title = (window_title or "").strip()

        if self._current is not None:
            same_bucket = (
                self._current["category"] == category
                and self._current["project"] == project
                and self._current["app_class"] == clean_cls
            )
            if same_bucket:
                self._current["window_title"] = clean_title
                self._current["workspace"] = workspace or self._current["workspace"]
                await self._publish_current_state()
                return self._current

            await self._flush_current_session(ended_at=ts)

        self._current = {
            "app_class": clean_cls,
            "window_title": clean_title,
            "category": category,
            "project": project,
            "is_productive": is_productive,
            "workspace": workspace or self._current_workspace,
            "started_at": ts,
        }
        await self._publish_current_state()
        return self._current

    async def record_external_activity(
        self,
        source: str,
        category: str,
        project: str,
        label: str,
        is_productive: bool = True,
        duration_seconds: int = 0,
    ) -> dict[str, Any]:
        """Registra atividade vinda de fontes externas (ex: Tailscale/Mobile) no Redis/Postgres."""
        now = datetime.now().astimezone()
        mobile_payload = {
            "source": source,
            "category": category,
            "project": project,
            "label": label,
            "is_productive": bool(is_productive),
            "updated_at": now.isoformat(),
        }
        await self.bus.set_state("mobile_context", mobile_payload, expire_seconds=3600)

        if duration_seconds >= self.min_session_seconds:
            start_dt = now - timedelta(seconds=int(duration_seconds))
            await self.storage.add_activity_session(
                app_class=source,
                window_title=label,
                category=category,
                project=project,
                started_at=start_dt,
                ended_at=now,
                duration_seconds=int(duration_seconds),
                is_productive=is_productive,
                source=source,
                user_id=self.user_id,
            )
        return mobile_payload

    async def _seed_initial_window(self) -> None:
        info = await self.provider.get_active_window()
        if info is not None:
            await self.handle_window_change(
                app_class=info.app_class,
                window_title=info.window_title,
                workspace=info.workspace,
            )

    async def _periodic_flush_loop(self) -> None:
        while self._running:
            await asyncio.sleep(min(60, self.periodic_flush_seconds))
            if not self._running or not self._current:
                continue
            now = datetime.now().astimezone()
            elapsed = (now - self._current["started_at"]).total_seconds()
            if elapsed >= self.periodic_flush_seconds:
                await self._flush_current_session(ended_at=now)
                self._current["started_at"] = now
                await self._publish_current_state()

    async def run_forever(self) -> None:
        """Loop principal multiplataforma delegando a captura ao `WindowFocusProvider` ativo."""
        self._running = True
        self._stop_event.clear()
        self._custom_rules = _load_custom_rules()
        await self.storage.ensure_temporal_tables()
        await self._seed_initial_window()

        async def _on_window_change(info: WindowInfo) -> None:
            await self.handle_window_change(
                app_class=info.app_class,
                window_title=info.window_title,
                workspace=info.workspace or self._current_workspace,
            )

        flush_task = asyncio.create_task(self._periodic_flush_loop())
        try:
            logger.info(f"[ActivityWatcher] Iniciando monitoramento via provider '{self.provider.name}'.")
            await self.provider.stream_events(_on_window_change, self._stop_event)
        finally:
            self._running = False
            self._stop_event.set()
            flush_task.cancel()
            try:
                await flush_task
            except asyncio.CancelledError:
                pass
            await self._flush_current_session()

    async def stop(self) -> None:
        """Encerra o watcher gravando a sessão em aberto caso tenha atingido o limiar."""
        self._running = False
        self._stop_event.set()
        await self._flush_current_session()
