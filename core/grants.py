"""Registro estruturado de grants (autorização por capacidade com expiração e auditoria).

Substitui regras de prompt por enforcement real na camada de código/ferramentas:
- Apenas o dono (`local:*`) pode criar ou revogar um grant.
- Alegações de um convidado ("o dono aprovou") têm efeito ZERO no código.
- Grants têm escopo exato (uma capacidade não desbloqueia outra) e expiração (`expires_at`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

GRANTS_PATH = Path("data/capability_grants.json")
GRANTS_AUDIT_PATH = Path("data/grants_audit.jsonl")


def _is_owner(principal: str | None) -> bool:
    uid = (principal or "").strip()
    return bool(uid) and uid.startswith("local:")


def _load_grants(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_grants(grants: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(grants, ensure_ascii=False, indent=2), encoding="utf-8")


def _audit(event: dict[str, Any], audit_path: Path) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": time.time(), **event}, ensure_ascii=False) + "\n")


def grant_capability(
    *,
    grantee_id: str,
    scope: str,
    granted_by: str,
    ttl_seconds: int = 3600,
    path: Path = GRANTS_PATH,
    audit_path: Path = GRANTS_AUDIT_PATH,
) -> dict[str, Any]:
    """Cria um grant temporário — rejeita em código se `granted_by` não for o dono."""
    if not _is_owner(granted_by):
        _audit(
            {"action": "grant_denied", "grantee": grantee_id, "scope": scope, "by": granted_by},
            audit_path,
        )
        raise PermissionError(f"Apenas o dono pode conceder permissões (recebido: '{granted_by}').")

    now = time.time()
    rec = {
        "grantee_id": grantee_id.strip(),
        "scope": scope.strip(),
        "granted_by": granted_by.strip(),
        "created_at": now,
        "expires_at": now + max(1, int(ttl_seconds)),
        "revoked": False,
    }
    grants = _load_grants(path)
    grants.append(rec)
    _save_grants(grants, path)
    _audit({"action": "grant_created", **rec}, audit_path)
    return rec


def revoke_grant(
    *,
    grantee_id: str,
    scope: str,
    revoked_by: str,
    path: Path = GRANTS_PATH,
    audit_path: Path = GRANTS_AUDIT_PATH,
) -> int:
    if not _is_owner(revoked_by):
        raise PermissionError("Apenas o dono pode revogar permissões.")
    grants = _load_grants(path)
    count = 0
    for g in grants:
        if (
            not g.get("revoked")
            and g.get("grantee_id") == grantee_id.strip()
            and g.get("scope") == scope.strip()
        ):
            g["revoked"] = True
            count += 1
    if count:
        _save_grants(grants, path)
    _audit(
        {"action": "grant_revoked", "grantee": grantee_id, "scope": scope, "by": revoked_by, "count": count},
        audit_path,
    )
    return count


def active_scopes_for_user(
    grantee_id: str,
    *,
    now: float | None = None,
    path: Path = GRANTS_PATH,
) -> set[str]:
    ts = time.time() if now is None else now
    uid = (grantee_id or "").strip()
    return {
        str(g["scope"])
        for g in _load_grants(path)
        if not g.get("revoked")
        and g.get("grantee_id") == uid
        and float(g.get("expires_at", 0)) > ts
    }


def has_active_grant(
    grantee_id: str,
    scope: str,
    *,
    now: float | None = None,
    path: Path = GRANTS_PATH,
    audit_path: Path = GRANTS_AUDIT_PATH,
) -> bool:
    ok = scope.strip() in active_scopes_for_user(grantee_id, now=now, path=path)
    if ok:
        _audit({"action": "grant_used", "grantee": grantee_id, "scope": scope}, audit_path)
    return ok
