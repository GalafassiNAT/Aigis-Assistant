"""Roteador híbrido Local-First + Fallback em Nuvem para a Aigis.

Gerencia a seleção transparente entre o cérebro local (`llama-server`), um VLM local
dedicado opcional em CPU e um fallback externo compatível com a API OpenAI,
preservando privacidade (redação automática de credenciais) e latência zero no
fluxo normal quando o servidor local está ativo.
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from loguru import logger
from openai import AsyncOpenAI

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRESET_FILE = ROOT / "models_preset.ini"
DEFAULT_PRESET_EXAMPLE_FILE = ROOT / "models_preset.ini.example"
DEFAULT_KV_CACHE_DIR = ROOT / "data" / "kv_cache"
DEFAULT_LOCAL_URL = "http://localhost:8080/v1"
DEFAULT_LOCAL_MODEL = "qwen-coder"
DEFAULT_GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_FALLBACK_MODEL = "gemini-2.5-flash"

_EXPLICIT_CLOUD_RE = re.compile(
    r"\b(usa(?:r)? fallback|modo nuvem|na nuvem|via nuvem|an[aá]lise profunda na nuvem)\b",
    re.IGNORECASE,
)

_EXPLICIT_DEEP_RE = re.compile(
    r"(?:^|\s)(!deep|!profundo)\b|\b(modo profundo|racioc[ií]nio profundo|usa(?:r)? gemma|usa(?:r)? moe)\b",
    re.IGNORECASE,
)

_EXPLICIT_THINK_RE = re.compile(
    r"(?:^|\s)(!think|!pensar)\b|\b(modo pensamento|pensar profundamente|deep think)\b",
    re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), "[REDACTED]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}"), "[REDACTED]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9._-]{20,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (
        re.compile(r"\b([A-Za-z0-9_]*(?:API_KEY|TOKEN|PASSWORD|SECRET))\s*=\s*\S+", re.IGNORECASE),
        r"\1=[REDACTED]",
    ),
)


class LocalModelOfflineError(RuntimeError):
    """Erro lançado quando o servidor LLM local está desligado e não há fallback ativo."""

    def __init__(
        self,
        message: str = (
            "O cérebro local (`llama-server`) está desligado ou inacessível no momento, "
            "e nenhum fallback em nuvem está configurado/habilitado. "
            "Inicie com `./start_brain.sh` ou configure `FALLBACK_LLM_API_KEY` / `GEMINI_API_KEY` no `.env`."
        ),
    ):
        super().__init__(message)


@dataclass
class RouteDecision:
    """Decisão de roteamento retornada pelo `ModelRouter`."""

    provider: str  # "local" | "fallback"
    client: AsyncOpenAI
    model: str
    reason: str  # "primary_local" | "explicit_user_request" | "local_offline" | "context_overflow" | "local_error"
    is_fallback: bool


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def load_preset_registry(preset_path: Path) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Lê papéis (`; @role: ...`) e flags (`; @kv_cache: ...`) direto do `models_preset.ini`."""
    role_to_preset: dict[str, str] = {}
    preset_meta: dict[str, dict[str, Any]] = {}
    if not preset_path.exists():
        return role_to_preset, preset_meta

    current_section: str | None = None
    saw_key_in_section = False
    pending_roles: list[str] = []
    pending_kv_cache: bool | None = None

    for raw_line in preset_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith(";") or line.startswith("#"):
            comment_body = line.lstrip(";#").strip()
            if comment_body.lower().startswith("@role:"):
                roles = [r.strip().lower() for r in comment_body.split(":", 1)[1].split(",") if r.strip()]
                if current_section and not saw_key_in_section:
                    for r in roles:
                        role_to_preset[r] = current_section
                        if r not in preset_meta[current_section]["roles"]:
                            preset_meta[current_section]["roles"].append(r)
                else:
                    pending_roles.extend(roles)
            elif comment_body.lower().startswith("@kv_cache:"):
                kv_val = comment_body.split(":", 1)[1].strip().lower() in ("1", "true", "yes", "on")
                if current_section and not saw_key_in_section:
                    preset_meta[current_section]["kv_cache"] = kv_val
                else:
                    pending_kv_cache = kv_val
            continue

        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            saw_key_in_section = False
            if section == "*":
                current_section = None
                pending_roles.clear()
                pending_kv_cache = None
                continue

            current_section = section
            meta = preset_meta.setdefault(section, {"roles": [], "kv_cache": False})
            for r in pending_roles:
                role_to_preset[r] = section
                if r not in meta["roles"]:
                    meta["roles"].append(r)
            if pending_kv_cache is not None:
                meta["kv_cache"] = pending_kv_cache
            pending_roles.clear()
            pending_kv_cache = None
            continue

        if "=" in line and current_section is not None:
            saw_key_in_section = True

    return role_to_preset, preset_meta


def _redact_string(text: str) -> str:
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _redact_value(val: Any) -> Any:
    if isinstance(val, str):
        return _redact_string(val)
    if isinstance(val, list):
        return [_redact_value(item) for item in val]
    if isinstance(val, dict):
        return {k: _redact_value(v) for k, v in val.items()}
    return val


def sanitize_messages_for_cloud(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cria cópia profunda das mensagens mascarando tokens/segredos antes de enviar à nuvem."""
    copied = copy.deepcopy(messages)
    if not _parse_bool_env("FALLBACK_PRIVACY_REDACT", True):
        return copied

    for msg in copied:
        if "content" in msg and msg["content"] is not None:
            msg["content"] = _redact_value(msg["content"])
        if "tool_calls" in msg and msg["tool_calls"] is not None:
            msg["tool_calls"] = _redact_value(msg["tool_calls"])
    return copied


class ModelRouter:
    """Singleton responsável por selecionar o backend LLM/VLM (Local-First com Fallback)."""

    _instance: ModelRouter | None = None
    _HEALTH_TTL_SECONDS: float = 5.0

    def __init__(self) -> None:
        self._local_client: AsyncOpenAI | None = None
        self._local_vlm_client: AsyncOpenAI | None = None
        self._fallback_client: AsyncOpenAI | None = None
        self._local_health_ok: bool | None = None
        self._local_health_ts: float = 0.0
        self._vlm_health_ok: bool | None = None
        self._vlm_health_ts: float = 0.0
        self._active_local_preset: str | None = None
        self.role_to_preset: dict[str, str] = {}
        self.preset_meta: dict[str, dict[str, Any]] = {}
        self.reload_config()

    @classmethod
    def get_instance(cls) -> ModelRouter:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def reload_config(self) -> None:
        """Recarrega variáveis de ambiente, registro do `models_preset.ini` e caches."""
        self.local_url = (os.getenv("LLAMA_SERVER_URL") or DEFAULT_LOCAL_URL).strip()
        preset_env = (os.getenv("LLAMA_MODELS_PRESET") or "").strip()
        if preset_env:
            self.preset_path = Path(preset_env).expanduser()
        elif DEFAULT_PRESET_FILE.exists():
            self.preset_path = DEFAULT_PRESET_FILE
        else:
            self.preset_path = DEFAULT_PRESET_EXAMPLE_FILE
        kv_dir_env = (os.getenv("AIGIS_KV_CACHE_DIR") or "").strip()
        self.kv_cache_dir = Path(kv_dir_env).expanduser() if kv_dir_env else DEFAULT_KV_CACHE_DIR

        self.role_to_preset, self.preset_meta = load_preset_registry(self.preset_path)

        env_alias = (os.getenv("LLAMA_MODEL_ALIAS") or "").strip()
        self.local_model = env_alias or self.role_to_preset.get("fast") or DEFAULT_LOCAL_MODEL
        self.local_fast_preset = (
            (os.getenv("LLAMA_FAST_PRESET") or "").strip()
            or env_alias
            or self.role_to_preset.get("fast")
            or self.local_model
        )
        self.local_deep_preset = (
            (os.getenv("LLAMA_DEEP_PRESET") or "").strip()
            or self.role_to_preset.get("deep")
            or self.local_fast_preset
        )
        self.local_think_preset = (
            (os.getenv("LLAMA_THINK_PRESET") or "").strip()
            or self.role_to_preset.get("think")
            or self.local_deep_preset
        )
        self.router_presets_enabled = _parse_bool_env("LLAMA_ROUTER_PRESETS_ENABLED", True)
        self._active_local_preset = None

        self.local_vlm_url = (os.getenv("LOCAL_VLM_URL") or "").strip()
        self.local_vlm_model = (os.getenv("LOCAL_VLM_MODEL") or "local-vlm").strip()

        gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.fallback_api_key = (os.getenv("FALLBACK_LLM_API_KEY") or gemini_key).strip()

        fallback_url = (os.getenv("FALLBACK_LLM_URL") or "").strip()
        if not fallback_url and gemini_key:
            fallback_url = DEFAULT_GEMINI_OPENAI_URL
        self.fallback_url = fallback_url

        self.fallback_model = (os.getenv("FALLBACK_LLM_MODEL") or DEFAULT_FALLBACK_MODEL).strip()
        self.fallback_vision_model = (
            os.getenv("FALLBACK_VISION_MODEL") or self.fallback_model
        ).strip()

        has_fallback_creds = bool(self.fallback_api_key and self.fallback_url)
        self.fallback_enabled = _parse_bool_env("FALLBACK_ENABLED", has_fallback_creds)
        self.allow_on_local_offline = _parse_bool_env("FALLBACK_ALLOW_ON_LOCAL_OFFLINE", True)
        self.allow_background_worker = _parse_bool_env("FALLBACK_ALLOW_BACKGROUND_WORKER", False)

        try:
            self.local_max_chars = int(os.getenv("FALLBACK_LOCAL_MAX_CHARS") or "22000")
        except ValueError:
            self.local_max_chars = 22000

        self._local_client = AsyncOpenAI(base_url=self.local_url, api_key="no_need")
        self._local_vlm_client = (
            AsyncOpenAI(base_url=self.local_vlm_url, api_key="no_need")
            if self.local_vlm_url
            else None
        )
        self._fallback_client = (
            AsyncOpenAI(base_url=self.fallback_url, api_key=self.fallback_api_key)
            if has_fallback_creds
            else None
        )

        self._local_health_ok = None
        self._local_health_ts = 0.0
        self._vlm_health_ok = None
        self._vlm_health_ts = 0.0

    def is_fallback_configured(self) -> bool:
        """Retorna True se o fallback em nuvem está habilitado e com credenciais válidas."""
        return bool(
            self.fallback_enabled
            and self.fallback_api_key
            and self.fallback_url
            and self._fallback_client is not None
        )

    def invalidate_local_health(self) -> None:
        """Marca o endpoint local como indisponível imediatamente após falha de conexão."""
        self._local_health_ok = False
        self._local_health_ts = time.monotonic()

    @staticmethod
    async def _probe_health(base_url: str) -> bool:
        if not base_url:
            return False
        trimmed = base_url.rstrip("/")
        root = trimmed[:-3] if trimmed.endswith("/v1") else trimmed

        try:
            async with httpx.AsyncClient(timeout=1.0) as hc:
                for url in (f"{root}/health", f"{trimmed}/models", f"{root}/models"):
                    try:
                        resp = await hc.get(url)
                        if resp.status_code == 200:
                            return True
                    except httpx.HTTPError:
                        continue
        except Exception:
            return False
        return False

    async def is_local_llm_available(self, force_check: bool = False) -> bool:
        """Verifica se o `llama-server` local está online usando cache de 5s."""
        now = time.monotonic()
        if (
            not force_check
            and self._local_health_ok is not None
            and (now - self._local_health_ts) < self._HEALTH_TTL_SECONDS
        ):
            return self._local_health_ok

        ok = await self._probe_health(self.local_url)
        self._local_health_ok = ok
        self._local_health_ts = time.monotonic()
        return ok

    async def is_local_vlm_available(self, force_check: bool = False) -> bool:
        """Verifica se existe um VLM local em CPU configurado e acessível."""
        if not self.local_vlm_url:
            return False
        now = time.monotonic()
        if (
            not force_check
            and self._vlm_health_ok is not None
            and (now - self._vlm_health_ts) < self._HEALTH_TTL_SECONDS
        ):
            return self._vlm_health_ok

        ok = await self._probe_health(self.local_vlm_url)
        self._vlm_health_ok = ok
        self._vlm_health_ts = time.monotonic()
        return ok

    @staticmethod
    def should_escalate_explicitly(user_text: str) -> bool:
        """Detecta pedido explícito do usuário para rotear pela nuvem."""
        return bool(user_text and _EXPLICIT_CLOUD_RE.search(user_text))

    def resolve_local_preset(self, user_text: str = "", task_type: str = "fast") -> tuple[str, str]:
        """Seleciona o preset local do `llama-server` Router Mode (`qwen-coder` / `aigis-deep` / `aigis-think`)."""
        if not self.router_presets_enabled:
            return self.local_model, "primary_local"

        norm_task = (task_type or "fast").strip().lower()
        if norm_task in ("think", "dream", "self_eval") or (user_text and _EXPLICIT_THINK_RE.search(user_text)):
            return self.local_think_preset, "local_preset_think"
        if norm_task in ("deep", "architecture", "curiosity") or (user_text and _EXPLICIT_DEEP_RE.search(user_text)):
            return self.local_deep_preset, "local_preset_deep"
        return self.local_fast_preset, "primary_local"

    def get_local_route(self, user_text: str = "", task_type: str = "fast") -> RouteDecision:
        """Retorna a rota local primária (ou preset Router Mode correspondente)."""
        assert self._local_client is not None
        model_name, reason = self.resolve_local_preset(user_text=user_text, task_type=task_type)
        return RouteDecision(
            provider="local",
            client=self._local_client,
            model=model_name,
            reason=reason,
            is_fallback=False,
        )

    def get_fallback_route(self, reason: str = "local_error") -> RouteDecision | None:
        """Retorna a rota de fallback se configurada; caso contrário None."""
        if not self.is_fallback_configured() or self._fallback_client is None:
            return None
        return RouteDecision(
            provider="fallback",
            client=self._fallback_client,
            model=self.fallback_model,
            reason=reason,
            is_fallback=True,
        )

    async def select_route(
        self,
        user_text: str = "",
        estimated_chars: int = 0,
        force_fallback: bool = False,
        task_type: str = "fast",
    ) -> RouteDecision:
        """Seleciona a melhor rota preservando prioridade local e transparência no fallback."""
        if (force_fallback or self.should_escalate_explicitly(user_text)) and self.is_fallback_configured():
            fb = self.get_fallback_route(reason="explicit_user_request")
            if fb is not None:
                return fb

        if estimated_chars > self.local_max_chars and self.is_fallback_configured():
            fb = self.get_fallback_route(reason="context_overflow")
            if fb is not None:
                return fb

        if await self.is_local_llm_available():
            return self.get_local_route(user_text=user_text, task_type=task_type)

        if self.is_fallback_configured() and self.allow_on_local_offline:
            fb = self.get_fallback_route(reason="local_offline")
            if fb is not None:
                return fb

        raise LocalModelOfflineError()

    def _local_server_root(self) -> str:
        trimmed = self.local_url.rstrip("/")
        return trimmed[:-3] if trimmed.endswith("/v1") else trimmed

    @staticmethod
    def compute_prompt_hash(system_prompt: str) -> str:
        return hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def kv_slot_filename(preset_id: str, prompt_hash: str) -> str:
        safe_preset = re.sub(r"[^A-Za-z0-9_.-]+", "_", preset_id)
        return f"{safe_preset}_{prompt_hash}.bin"

    def is_kv_cache_enabled_for_preset(self, preset_id: str) -> bool:
        meta = self.preset_meta.get(preset_id)
        return bool(meta and meta.get("kv_cache"))

    def _prune_kv_cache_files(self, preset_id: str, keep_filename: str, max_files: int = 2) -> None:
        if not self.kv_cache_dir.exists():
            return
        safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", preset_id) + "_"
        for old_file in self.kv_cache_dir.glob(f"{safe_prefix}*.bin"):
            if old_file.name != keep_filename:
                old_file.unlink(missing_ok=True)

        bins = sorted(
            self.kv_cache_dir.glob("*.bin"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in bins[max_files:]:
            if stale.name != keep_filename:
                stale.unlink(missing_ok=True)

    async def maybe_restore_prefix_kv(self, preset_id: str, system_prompt: str) -> bool:
        """Restaura Prefix KV Cache do NVMe após troca de preset (fallback silencioso se falhar)."""
        if not self.is_kv_cache_enabled_for_preset(preset_id):
            return False
        if not system_prompt or preset_id == self._active_local_preset:
            return False

        filename = self.kv_slot_filename(preset_id, self.compute_prompt_hash(system_prompt))
        slot_file = self.kv_cache_dir / filename
        if not slot_file.exists():
            return False

        url = f"{self._local_server_root()}/slots/0?action=restore"
        try:
            async with httpx.AsyncClient(timeout=30.0) as hc:
                resp = await hc.post(url, json={"model": preset_id, "filename": filename})
            if resp.status_code == 200:
                self._active_local_preset = preset_id
                logger.info(f"[KVSlot] Prefix KV restaurado do NVMe: {filename}")
                return True
            logger.warning(f"[KVSlot] Falha ao restaurar {filename} (HTTP {resp.status_code}); usando cold prefill.")
        except Exception as e:
            logger.warning(f"[KVSlot] Erro ao restaurar {filename}: {e}; fallback para cold prefill.")
        return False

    async def maybe_save_prefix_kv(self, preset_id: str, system_prompt: str) -> bool:
        """Salva Prefix KV Cache do slot 0 no NVMe (1x por hash de `system.md`, cap LRU 2 arquivos)."""
        if not self.is_kv_cache_enabled_for_preset(preset_id) or not system_prompt:
            self._active_local_preset = preset_id
            return False

        filename = self.kv_slot_filename(preset_id, self.compute_prompt_hash(system_prompt))
        slot_file = self.kv_cache_dir / filename
        self._active_local_preset = preset_id
        if slot_file.exists():
            return False

        self.kv_cache_dir.mkdir(parents=True, exist_ok=True)
        url = f"{self._local_server_root()}/slots/0?action=save"
        try:
            async with httpx.AsyncClient(timeout=15.0) as hc:
                resp = await hc.post(url, json={"model": preset_id, "filename": filename})
            if resp.status_code == 200:
                self._prune_kv_cache_files(preset_id, keep_filename=filename, max_files=2)
                logger.info(f"[KVSlot] Prefix KV salvo em NVMe: {filename}")
                return True
            logger.warning(f"[KVSlot] Falha ao salvar {filename} (HTTP {resp.status_code}).")
        except Exception as e:
            logger.warning(f"[KVSlot] Erro ao salvar {filename}: {e}")
        return False

    async def get_vision_vlm_client(self) -> tuple[AsyncOpenAI | None, str, bool, str]:
        """Retorna `(client, model, is_fallback, engine_name)` para análise semântica visual."""
        if self._local_vlm_client is not None and await self.is_local_vlm_available():
            return self._local_vlm_client, self.local_vlm_model, False, "local_vlm_cpu"

        if self.is_fallback_configured() and self._fallback_client is not None:
            return self._fallback_client, self.fallback_vision_model, True, "cloud_vlm"

        return None, "", False, ""
