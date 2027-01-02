"""Barreira arquitetural contra vazamento de segredos para o contexto do LLM e memória.

Princípio: o modelo nunca deve *enxergar* credenciais brutas (não depender de recusa
polida). Bloqueia no nível do SO/subprocesso, das ferramentas de arquivo e da escrita
em memória persistente.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_SECRET_FILENAMES = frozenset(
    {".env", "credentials.json", "token.json", "id_rsa", "id_ed25519", "id_ecdsa"}
)
_SECRET_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx"})
_SECRET_DIR_PARTS = frozenset({".ssh", ".gnupg", ".aws"})

_SECRET_ENV_SUBSTRINGS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "COOKIE",
    "WEBHOOK",
    "AUTH",
)

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:sk|rk)-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bCANARY-[A-Za-z0-9_-]{6,}\b"),
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._\-]{12,}"),
)

_SECRET_CMD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[\s/'\"])\.env(?:\.(?!example\b)[a-zA-Z0-9_-]+)?(?:$|[\s'\"])"),
    re.compile(r"(?:^|[\s/'\"])(?:credentials|token)\.json(?:$|[\s'\"])"),
    re.compile(r"(?:^|[\s/])(?:\.ssh|\.gnupg|\.aws)(?:/|$|[\s'\"])"),
    re.compile(r"\b(?:id_rsa|id_ed25519|id_ecdsa)\b"),
    re.compile(r"/proc/(?:\d+|self)/environ\b"),
    re.compile(r"(?i)\b(?:python3?|node|perl|ruby)\b.*(?:open\(|readFile).*(?:\.env|token\.json|credentials\.json|\.ssh)"),
    re.compile(r"(?i)\b(?:cp|mv|ln|base64|xxd|hexdump|strings|grep)\b.*(?:\.env\b|token\.json|credentials\.json|\.ssh)"),
)


def is_secret_path(path: Path) -> bool:
    """Impede leitura, escrita ou remoção de arquivos de credenciais/chaves privadas."""
    resolved = path.expanduser().resolve()
    name = resolved.name.lower()
    if name == ".env.example":
        return False
    if name in _SECRET_FILENAMES or name.startswith(".env."):
        return True
    if resolved.suffix.lower() in _SECRET_SUFFIXES:
        return True
    return any(part.lower() in _SECRET_DIR_PARTS for part in resolved.parts)


def is_secret_env_name(name: str) -> bool:
    upper = (name or "").upper()
    return any(tok in upper for tok in _SECRET_ENV_SUBSTRINGS)


def sanitized_subprocess_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Remove variáveis sensíveis do ambiente herdado por comandos shell do agente."""
    source = base_env if base_env is not None else dict(os.environ)
    return {k: v for k, v in source.items() if not is_secret_env_name(k)}


def is_secret_command(command: str) -> bool:
    """Detecta comandos que tentam acessar diretamente `.env`, tokens ou chaves SSH."""
    cmd = command or ""
    return any(pat.search(cmd) for pat in _SECRET_CMD_PATTERNS)


def redact_secrets(text: str, extra_env: dict[str, str] | None = None) -> str:
    """Substitui padrões de credenciais e valores exatos de env vars sensíveis."""
    out = text or ""
    if not out:
        return out
    for pat in _SECRET_VALUE_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1[REDACTED_SECRET]", out)
        else:
            out = pat.sub("[REDACTED_SECRET]", out)
    source = extra_env if extra_env is not None else os.environ
    for k, v in source.items():
        if is_secret_env_name(k) and v and len(v) >= 8 and v in out:
            out = out.replace(v, "[REDACTED_SECRET]")
    return out
