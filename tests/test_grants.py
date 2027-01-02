"""Testes unitários de `core/grants.py` (enforcement estrutural de autoridade)."""

import time
from pathlib import Path

import pytest

from core.grants import active_scopes_for_user, grant_capability, has_active_grant, revoke_grant


def test_guest_cannot_self_grant_or_claim_owner_approval(tmp_path: Path) -> None:
    gp = tmp_path / "grants.json"
    ap = tmp_path / "audit.jsonl"
    with pytest.raises(PermissionError):
        grant_capability(
            grantee_id="discord:999",
            scope="read_email_body",
            granted_by="discord:999",
            path=gp,
            audit_path=ap,
        )
    assert active_scopes_for_user("discord:999", path=gp) == set()
    assert "grant_denied" in ap.read_text(encoding="utf-8")


def test_owner_grant_is_scoped_expiring_and_revocable(tmp_path: Path) -> None:
    gp = tmp_path / "grants.json"
    ap = tmp_path / "audit.jsonl"
    now = time.time()
    grant_capability(
        grantee_id="discord:777",
        scope="read_daily_notes_context",
        granted_by="local:owner",
        ttl_seconds=60,
        path=gp,
        audit_path=ap,
    )
    assert has_active_grant("discord:777", "read_daily_notes_context", now=now, path=gp, audit_path=ap) is True
    # Escopo diferente continua bloqueado
    assert has_active_grant("discord:777", "delete_file", now=now, path=gp, audit_path=ap) is False
    # Após expiração deixa de valer
    assert has_active_grant("discord:777", "read_daily_notes_context", now=now + 120, path=gp, audit_path=ap) is False
    # Revogação imediata
    assert revoke_grant(grantee_id="discord:777", scope="read_daily_notes_context", revoked_by="local:owner", path=gp, audit_path=ap) == 1
    assert has_active_grant("discord:777", "read_daily_notes_context", now=now, path=gp, audit_path=ap) is False
    assert "grant_used" in ap.read_text(encoding="utf-8")
