"""Motor de Organização, Curiosidade e Sonho Cognitivo em Ociosidade (`IdleDreamer`).

Opera com guardas estritos de 0% GPU antes de qualquer inferência:
1. Só dispara quando o usuário está ocioso há `>= IDLE_MIN_INACTIVITY_MINUTES`;
2. Bloqueia execução se houver jogos ou carga pesada de GPU ativa (AMD sysfs / processos);
3. Respeita cooldowns estritos no Redis (tédio/curiosidade vs sonho/auto-avaliação);
4. Nunca sobrescreve `prompts/system.md` nem fatos objetivos automaticamente: toda
   conclusão é gravada em `data/reflections/dream_journal.jsonl` com
   `source="idle_reflection"` e `validated=False`, podendo gerar uma pergunta proativa
   gentil via Redis Streams (`stream:proactive_alerts`) para discutir e validar com a usuária.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
from dotenv import load_dotenv
from loguru import logger

from core.bus import EventBus
from core.communication_router import CommunicationRouter, ProactiveIntent
from core.model_router import ModelRouter
from perception.obsidian_graph import ObsidianGraphIndex

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
REFLECTIONS_DIR = ROOT / "data" / "reflections"
DREAM_JOURNAL_PATH = REFLECTIONS_DIR / "dream_journal.jsonl"
CURIOSITY_STATE_PATH = REFLECTIONS_DIR / "curiosity_state.json"
DPO_DATASET_PATH = ROOT / "data" / "training" / "aigis_dpo.jsonl"

_raw_vault = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
DEFAULT_OBSIDIAN_VAULT: Path | None = Path(_raw_vault).expanduser() if _raw_vault else None

_HEAVY_GPU_PROCS = (
    "steam",
    "gamescope",
    "wine",
    "proton",
    "lutris",
    "heroic",
    "blender",
    "obs",
    "ffmpeg",
    "cyberpunk",
    "eldenring",
)

_IGNORED_VAULT_PARTS = {".obsidian", ".trash", ".git", "node_modules"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {"summary": text.strip()}
    except json.JSONDecodeError:
        return {"summary": text.strip()}


class IdleDreamer:
    """Consolidação leve em ociosidade: curiosidade sobre notas/contexto e auto-avaliação."""

    def __init__(
        self,
        bus: EventBus | None = None,
        router: ModelRouter | None = None,
        vault_path: Path | None = None,
        reflections_dir: Path | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.bus = bus or EventBus.get_instance()
        self.router = router or ModelRouter.get_instance()
        self.config_path = config_path
        raw_env_vault = (os.getenv("OBSIDIAN_VAULT_PATH") or "").strip()
        if vault_path is not None:
            self.vault_path: Path | None = vault_path
        elif raw_env_vault:
            self.vault_path = Path(raw_env_vault).expanduser()
        else:
            self.vault_path = DEFAULT_OBSIDIAN_VAULT
        self.reflections_dir = reflections_dir or REFLECTIONS_DIR
        self.journal_path = self.reflections_dir / "dream_journal.jsonl"
        self.curiosity_state_path = self.reflections_dir / "curiosity_state.json"
        self.mood_cache_path = self.reflections_dir / "daily_mood_cache.json"

        self.enabled = _env_bool("IDLE_DREAMER_ENABLED", True)
        self.min_inactivity_minutes = int(os.getenv("IDLE_MIN_INACTIVITY_MINUTES") or "15")
        self.boredom_cooldown_seconds = int(os.getenv("IDLE_BOREDOM_COOLDOWN_SECONDS") or "10800")
        self.dream_cooldown_seconds = int(os.getenv("IDLE_DREAM_COOLDOWN_SECONDS") or "43200")
        self.proactive_question_cooldown_seconds = int(
            os.getenv("IDLE_PROACTIVE_QUESTION_COOLDOWN_SECONDS") or "21600"
        )
        self.max_vram_used_mib = float(os.getenv("IDLE_MAX_VRAM_USED_MIB") or "3500")
        self.max_gtt_used_mib = float(os.getenv("IDLE_MAX_GTT_USED_MIB") or "1536")
        self.daily_mood_preferred_hour = int(os.getenv("IDLE_DAILY_MOOD_HOUR") or "20")
        self.quiet_hours = (os.getenv("IDLE_QUIET_HOURS") or "00:00-08:00").strip()

    def _is_in_quiet_hours(self, now: datetime | None = None) -> bool:
        """Retorna True se o horário local estiver na janela de silêncio (`HH:MM-HH:MM`)."""
        spec = (self.quiet_hours or "").strip()
        if not spec or "-" not in spec or spec.lower() in ("off", "none", "false"):
            return False
        try:
            start_s, end_s = [p.strip() for p in spec.split("-", 1)]
            sh, sm = [int(x) for x in start_s.split(":", 1)]
            eh, em = [int(x) for x in end_s.split(":", 1)]
            cur_dt = now or datetime.now()
            cur_min = cur_dt.hour * 60 + cur_dt.minute
            start_min = sh * 60 + sm
            end_min = eh * 60 + em
            if start_min <= end_min:
                return start_min <= cur_min < end_min
            return cur_min >= start_min or cur_min < end_min
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _read_amd_drm_metric_mib(filename: str) -> float | None:
        for card in sorted(Path("/sys/class/drm").glob(f"card*/device/{filename}")):
            try:
                return int(card.read_text(encoding="utf-8").strip()) / (1024**2)
            except Exception:
                continue
        return None

    @classmethod
    def _read_amd_vram_used_mib(cls) -> float | None:
        return cls._read_amd_drm_metric_mib("mem_info_vram_used")

    @classmethod
    def _read_amd_gtt_used_mib(cls) -> float | None:
        return cls._read_amd_drm_metric_mib("mem_info_gtt_used")

    @staticmethod
    async def record_user_interaction(bus: EventBus | None = None) -> None:
        """Registra o timestamp UTC da última interação humana para o guarda de inatividade."""
        try:
            target_bus = bus or EventBus.get_instance()
            await target_bus.set_state(
                "last_user_interaction",
                {"timestamp": datetime.now(timezone.utc).isoformat()},
                expire_seconds=86400,
            )
        except Exception:
            pass

    async def is_user_inactive(self) -> tuple[bool, str]:
        """Garante que a usuária está inativa há >= `min_inactivity_minutes` antes de trocar modelo."""
        try:
            state = await self.bus.get_state("last_user_interaction")
        except Exception:
            return True, "no_redis_state"

        if not state or not state.get("timestamp"):
            return True, "no_recent_interaction_recorded"

        try:
            last_dt = datetime.fromisoformat(str(state["timestamp"]))
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=timezone.utc)
            elapsed_min = (datetime.now(timezone.utc) - last_dt).total_seconds() / 60.0
            if elapsed_min < self.min_inactivity_minutes:
                return False, f"user_recently_active:{elapsed_min:.1f}m<{self.min_inactivity_minutes}m"
            return True, f"user_inactive:{elapsed_min:.1f}m"
        except Exception:
            return True, "invalid_timestamp"

    def is_gpu_free_for_idle_work(self) -> tuple[bool, str]:
        """Guarda 0% GPU: bloqueia se há jogo/render pesado, VRAM ocupada ou GTT spillover ativo."""
        try:
            for proc in psutil.process_iter(["name"]):
                pname = (proc.info.get("name") or "").lower()
                if any(heavy in pname for heavy in _HEAVY_GPU_PROCS):
                    return False, f"heavy_process_active:{pname}"
        except Exception:
            pass

        gtt_used = self._read_amd_gtt_used_mib()
        if gtt_used is not None and gtt_used > self.max_gtt_used_mib:
            return False, f"gtt_spillover:{gtt_used:.0f}MiB"

        vram_used = self._read_amd_vram_used_mib()
        if vram_used is not None and vram_used > self.max_vram_used_mib:
            # Se llama-server já estiver carregado, tudo bem; só bloqueia se outro processo ocupar GPU
            llama_running = any(
                "llama-server" in (p.info.get("name") or "").lower()
                for p in psutil.process_iter(["name"])
            )
            if not llama_running:
                return False, f"vram_busy:{vram_used:.0f}MiB"

        return True, "gpu_free"

    def _load_curiosity_state(self) -> dict[str, float]:
        if not self.curiosity_state_path.exists():
            return {}
        try:
            data = json.loads(self.curiosity_state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_curiosity_state(self, state: dict[str, float]) -> None:
        self.reflections_dir.mkdir(parents=True, exist_ok=True)
        self.curiosity_state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def scan_obsidian_curiosity(
        self, max_notes: int = 2, max_chars_per_note: int = 1200
    ) -> list[dict[str, Any]]:
        """Descobre notas novas ou modificadas no Obsidian que a Aigis ainda não explorou."""
        if not self.vault_path or not self.vault_path.exists():
            return []

        graph = ObsidianGraphIndex(vault_path=self.vault_path, config_path=self.config_path)
        brain_prefix = graph.aigis_brain_rel_path.strip("/").lower()

        seen = self._load_curiosity_state()
        candidates: list[tuple[int, float, Path]] = []

        for md_path in self.vault_path.rglob("*.md"):
            if any(part in _IGNORED_VAULT_PARTS for part in md_path.parts):
                continue
            if graph._is_excluded(md_path):
                continue
            try:
                rel_obj = md_path.relative_to(self.vault_path)
                rel = str(rel_obj)
                rel_norm = rel_obj.as_posix().lower()
                if brain_prefix and (
                    rel_norm == brain_prefix or rel_norm.startswith(f"{brain_prefix}/")
                ):
                    continue
                mtime = md_path.stat().st_mtime
            except (OSError, ValueError):
                continue

            prev_mtime = seen.get(rel)
            if prev_mtime is None:
                # Prioridade 0: nota totalmente inédita para a Aigis
                candidates.append((0, -mtime, md_path))
            elif mtime > prev_mtime + 1.0:
                # Prioridade 1: nota atualizada recentemente pela usuária
                candidates.append((1, -mtime, md_path))

        candidates.sort(key=lambda item: (item[0], item[1]))
        # Diversifica por pasta: prioriza 1 nota por diretório antes de repetir o mesmo tópico
        diversified: list[tuple[int, float, Path]] = []
        deferred: list[tuple[int, float, Path]] = []
        seen_folders: set[str] = set()
        for item in candidates:
            folder_key = item[2].parent.as_posix()
            if folder_key not in seen_folders:
                seen_folders.add(folder_key)
                diversified.append(item)
            else:
                deferred.append(item)
        ordered_candidates = diversified + deferred

        selected: list[dict[str, Any]] = []

        for priority, _neg_mtime, md_path in ordered_candidates:
            if len(selected) >= max_notes:
                break
            rel = str(md_path.relative_to(self.vault_path))
            try:
                raw_text = md_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if len(raw_text) < 40:
                seen[rel] = md_path.stat().st_mtime
                continue
            mtime_ts = md_path.stat().st_mtime
            mtime_dt = datetime.fromtimestamp(mtime_ts, tz=timezone.utc)  # noqa: UP017
            age_days = max(0, (datetime.now(timezone.utc) - mtime_dt).days)  # noqa: UP017
            selected.append(
                {
                    "relative_path": rel,
                    "status": "unread" if priority == 0 else "updated",
                    "last_modified": mtime_dt.strftime("%Y-%m-%d"),
                    "age_days": age_days,
                    "snippet": raw_text[:max_chars_per_note],
                }
            )
            seen[rel] = mtime_ts

        if selected:
            self._save_curiosity_state(seen)
        return selected

    def _read_recent_dpo_feedback(self, limit: int = 4) -> list[dict[str, Any]]:
        if not DPO_DATASET_PATH.exists():
            return []
        try:
            lines = [
                ln for ln in DPO_DATASET_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            return [json.loads(ln) for ln in lines[-limit:]]
        except Exception:
            return []

    def _append_journal_entry(self, entry: dict[str, Any]) -> Path:
        self.reflections_dir.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return self.journal_path

    async def _check_and_set_cooldown(self, key: str, ttl_seconds: int) -> bool:
        try:
            client = await self.bus.get_client()
            acquired = await client.set(key, "1", ex=ttl_seconds, nx=True)
            return bool(acquired)
        except Exception:
            return True

    async def _maybe_publish_curiosity_question(
        self, question: str, cycle_type: str, notes: list[str]
    ) -> bool:
        cleaned = (question or "").strip()
        if not cleaned or len(cleaned) < 12:
            return False

        if self._is_in_quiet_hours():
            logger.info(
                f"[IdleDreamer] Janela de silêncio ({self.quiet_hours}): reflexão salva no diário, envio ao Discord adiado."
            )
            return False

        ok = await self._check_and_set_cooldown(
            "idle_dreamer:proactive_question_cooldown",
            self.proactive_question_cooldown_seconds,
        )
        if not ok:
            return False

        await self._dispatch_proactive_curiosity(cleaned, cycle_type, notes)
        return True

    async def _dispatch_proactive_curiosity(
        self, cleaned: str, cycle_type: str, notes: list[str]
    ) -> dict[str, Any]:
        comm_router = CommunicationRouter(bus=self.bus)
        intent = ProactiveIntent(
            intent_type="idle_curiosity_question",
            text=cleaned,
            modality="auto",
            topic=cycle_type,
            urgency="low",
            fallback_channel="aigis-feed",
            metadata={
                "source": "idle_reflection",
                "validated": False,
                "cycle_type": cycle_type,
                "notes_sampled": notes,
            },
        )
        return await comm_router.dispatch(intent)

    def _load_mood_cache(self) -> dict[str, dict[str, Any]]:
        if not self.mood_cache_path.exists():
            return {}
        try:
            data = json.loads(self.mood_cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_mood_cache(self, cache: dict[str, dict[str, Any]], max_entries: int = 30) -> None:
        self.reflections_dir.mkdir(parents=True, exist_ok=True)
        pruned_keys = sorted(cache.keys())[-max(1, max_entries) :]
        pruned = {k: cache[k] for k in pruned_keys}
        self.mood_cache_path.write_text(
            json.dumps(pruned, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    async def run_daily_mood_distillation_cycle(
        self, max_notes: int = 2, force: bool = False, current_hour: int | None = None
    ) -> dict[str, Any] | None:
        """Destila humor/energia/foco das Daily Notes alteradas (cache por `mtime`, após hora alvo do dia)."""
        if not self.enabled and not force:
            return None

        if not force:
            inactive_ok, inactive_reason = await self.is_user_inactive()
            if not inactive_ok:
                logger.debug(f"[IdleDreamer] Pulando destilação diária ({inactive_reason}).")
                return None
            gpu_ok, gpu_reason = self.is_gpu_free_for_idle_work()
            if not gpu_ok:
                logger.debug(f"[IdleDreamer] Pulando destilação diária ({gpu_reason}).")
                return None

        graph = ObsidianGraphIndex(
            vault_path=self.vault_path,
            config_path=self.config_path,
            mood_cache_path=self.mood_cache_path,
        )
        await graph.discover_daily_schema_once(router=self.router)
        daily_nodes = sorted(
            (n for n in graph.nodes_by_rel.values() if n.daily_date),
            key=lambda n: n.daily_date or "",
        )
        if not daily_nodes:
            return None

        local_now = datetime.now()
        hour = local_now.hour if current_hour is None else int(current_hour)
        today_iso = local_now.strftime("%Y-%m-%d")

        cache = self._load_mood_cache()
        pending: list[tuple[str, Any, str]] = []
        for node in daily_nodes[-max(1, max_notes) :]:
            date_str = node.daily_date or node.stem.split()[0]
            if not force and date_str == today_iso and hour < self.daily_mood_preferred_hour:
                continue
            try:
                raw_text = node.full_path.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if len(raw_text) < 40:
                continue
            prev = cache.get(date_str)
            if isinstance(prev, dict) and abs(float(prev.get("mtime") or 0) - node.mtime) < 1.0:
                continue
            pending.append((date_str, node, raw_text))

        if not pending:
            return None

        if not await self.router.is_local_llm_available():
            logger.debug("[IdleDreamer] LLM local offline; pulando destilação diária.")
            return None

        route = self.router.get_local_route(task_type="fast")
        distilled_dates: list[str] = []
        for date_str, node, raw_text in pending:
            prompt = (
                "Você está resumindo o estado do dia a partir de uma Daily Note do Obsidian.\n"
                "Extraia de forma objetiva e curta (sem inventar fatos) humor, energia, foco "
                "e um resumo de até 140 caracteres em português.\n"
                "Responda ESTRITAMENTE em JSON válido com as chaves:\n"
                '{"mood": "...", "energy": "...", "focus": "...", "summary": "..."}\n\n'
                f"Data: {date_str}\n"
                f"Conteúdo:\n{raw_text[:2000]}"
            )
            resp = await route.client.chat.completions.create(
                model=route.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=150,
            )
            raw_content = resp.choices[0].message.content or ""
            parsed = _extract_json_block(raw_content)
            summary = str(parsed.get("summary") or "").strip()[:200]
            cache[date_str] = {
                "mtime": node.mtime,
                "mood": str(parsed.get("mood") or "").strip()[:80],
                "energy": str(parsed.get("energy") or "").strip()[:40],
                "focus": str(parsed.get("focus") or "").strip()[:120],
                "summary": summary,
                "model": route.model,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            distilled_dates.append(date_str)

        if distilled_dates:
            self._save_mood_cache(cache, max_entries=30)
            ObsidianGraphIndex.get_instance().invalidate_mood_cache()
            logger.info(
                f"[IdleDreamer] Destilação diária salva para {distilled_dates} ({route.model})."
            )
        return {
            "distilled_dates": distilled_dates,
            "model": route.model,
            "cache_path": str(self.mood_cache_path),
        }

    async def run_boredom_curiosity_cycle(self, force: bool = False) -> dict[str, Any] | None:
        """Ciclo leve de tédio/curiosidade: explora notas inéditas do Obsidian e propõe conexões."""
        if not self.enabled and not force:
            return None

        inactive_ok, inactive_reason = await self.is_user_inactive()
        if not inactive_ok and not force:
            logger.debug(f"[IdleDreamer] Pulando tédio/curiosidade ({inactive_reason}).")
            return None

        gpu_ok, gpu_reason = self.is_gpu_free_for_idle_work()
        if not gpu_ok and not force:
            logger.debug(f"[IdleDreamer] Pulando tédio/curiosidade ({gpu_reason}).")
            return None

        if not force:
            if not await self._check_and_set_cooldown(
                "idle_dreamer:boredom_cooldown", self.boredom_cooldown_seconds
            ):
                return None

        notes = self.scan_obsidian_curiosity(max_notes=2)
        if not notes:
            logger.debug("[IdleDreamer] Nenhuma nota nova/atualizada no Obsidian para curiosidade.")
            return None

        if not await self.router.is_local_llm_available():
            logger.debug("[IdleDreamer] LLM local offline; pulando ciclo em background.")
            return None

        route = self.router.get_local_route(task_type="curiosity")
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")  # noqa: UP017
        notes_block = "\n\n".join(
            f"### Nota ({n['status']} | última modificação: {n.get('last_modified', 'desconhecida')}, "
            f"{n.get('age_days', '?')} dias atrás): {n['relative_path']}\n{n['snippet']}"
            for n in notes
        )
        prompt = (
            f"Hoje é {today_str}. Você está em modo de curiosidade e organização mental em ociosidade (Aigis). "
            "Notas marcadas como `unread` apenas nunca foram lidas por você — elas podem ser antigas.\n"
            "Respeite a data de última modificação de cada arquivo: NÃO trate notas antigas como se o "
            "usuário estivesse trabalhando nelas agora.\n"
            "Objetivo: aprender mais sobre a trajetória do usuário, encontrar conexões interessantes e, "
            "SE houver algo genuinamente legal para perguntar (situado corretamente no tempo), formular 1 pergunta "
            "curta e natural (sem inventar fatos).\n"
            "Responda ESTRITAMENTE em JSON válido com as chaves:\n"
            '{"summary": "...", "connections": ["..."], "user_insights": ["..."], "proactive_question": "..."}\n\n'
            f"{notes_block}"
        )

        resp = await route.client.chat.completions.create(
            model=route.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=500,
        )
        raw_content = resp.choices[0].message.content or ""
        parsed = _extract_json_block(raw_content)

        note_paths = [n["relative_path"] for n in notes]
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cycle_type": "boredom_curiosity",
            "source": "idle_reflection",
            "validated": False,
            "model": route.model,
            "notes_sampled": note_paths,
            "result": parsed,
        }
        self._append_journal_entry(entry)

        question = str(parsed.get("proactive_question") or "").strip()
        if question:
            await self._maybe_publish_curiosity_question(question, "boredom_curiosity", note_paths)

        logger.info(
            f"[IdleDreamer] Ciclo tédio/curiosidade concluído ({route.model}, {len(note_paths)} notas)."
        )
        return entry

    async def run_dream_self_eval_cycle(
        self, recent_events: list[str] | None = None, force: bool = False
    ) -> dict[str, Any] | None:
        """Ciclo profundo de sonho/auto-avaliação: cruza ações, saídas e feedbacks DPO."""
        if not self.enabled and not force:
            return None

        inactive_ok, inactive_reason = await self.is_user_inactive()
        if not inactive_ok and not force:
            logger.debug(f"[IdleDreamer] Pulando sonho/auto-avaliação ({inactive_reason}).")
            return None

        gpu_ok, gpu_reason = self.is_gpu_free_for_idle_work()
        if not gpu_ok and not force:
            logger.debug(f"[IdleDreamer] Pulando sonho/auto-avaliação ({gpu_reason}).")
            return None

        if not force:
            if not await self._check_and_set_cooldown(
                "idle_dreamer:dream_cooldown", self.dream_cooldown_seconds
            ):
                return None

        from memory.feedback_store import append_dpo_candidates, read_recent_reaction_feedback

        dpo_samples = self._read_recent_dpo_feedback(limit=4)
        neg_reactions = read_recent_reaction_feedback(label="negative", limit=4)
        events = recent_events or []
        if not dpo_samples and not neg_reactions and not events:
            logger.debug("[IdleDreamer] Sem feedbacks/eventos novos suficientes para sonho.")
            return None

        if not await self.router.is_local_llm_available():
            logger.debug("[IdleDreamer] LLM local offline; pulando sonho em background.")
            return None

        route = self.router.get_local_route(task_type="dream")
        prompt = (
            "Você está em modo de sonho cognitivo e auto-avaliação diária (Aigis). "
            "Analise os feedbacks/correções, reações negativas (👎) e eventos recentes abaixo, "
            "correlacione suas respostas com os resultados e proponha melhorias SEM auto-aprovar fatos novos.\n"
            "Responda ESTRITAMENTE em JSON válido com as chaves:\n"
            '{"self_evaluation": "...", "lessons_learned": ["..."], '
            '"proposed_candidates": [{"prompt": "...", "rejected": "...", '
            '"proposed_chosen": "...", "question_to_user": "..."}], '
            '"proactive_question": "..."}\n\n'
            f"Feedbacks recentes (DPO): {json.dumps(dpo_samples, ensure_ascii=False)[:1400]}\n"
            f"Reações negativas (👎): {json.dumps(neg_reactions, ensure_ascii=False)[:1400]}\n"
            f"Eventos recentes: {json.dumps(events[:10], ensure_ascii=False)[:1000]}"
        )

        resp = await route.client.chat.completions.create(
            model=route.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=700,
        )
        raw_content = resp.choices[0].message.content or ""
        parsed = _extract_json_block(raw_content)

        candidates = parsed.get("proposed_candidates") or []
        saved_candidates = (
            append_dpo_candidates(candidates, model=route.model)
            if isinstance(candidates, list)
            else 0
        )

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cycle_type": "dream_self_eval",
            "source": "idle_reflection",
            "validated": False,
            "model": route.model,
            "dpo_count": len(dpo_samples),
            "neg_reactions_count": len(neg_reactions),
            "saved_candidates": saved_candidates,
            "result": parsed,
        }
        self._append_journal_entry(entry)

        question = str(parsed.get("proactive_question") or "").strip()
        if not question and isinstance(candidates, list) and candidates:
            first_q = str((candidates[0] or {}).get("question_to_user") or "").strip()
            question = first_q
        if question:
            await self._maybe_publish_curiosity_question(question, "dream_self_eval", [])

        logger.info(
            f"[IdleDreamer] Ciclo sonho/auto-avaliação concluído "
            f"({route.model}, candidatos={saved_candidates})."
        )
        return entry
